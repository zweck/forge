"""Single-stream, read-only native checkpoint benchmark. No daemon or service changes."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

BASE = Path(__file__).resolve().parents[1]
NEMO = BASE / "backends" / "nemochonk"
sys.path.insert(0, str(NEMO / "tools"))
from runtime import Runtime
from memory_options import add_memory_options, MemoryPolicy
from chat_template import TekkenCodec

def disk():
    data = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    return int(data["read_bytes"])

def emit(event, **values):
    print(json.dumps(dict(event=event, **values), ensure_ascii=False), flush=True)

def point(rt):
    return rt.gpu_stats()['experts'], disk()

def delta(start, end):
    a, b = start[0], end[0]
    d = {key: b[key] - a[key] for key in ('hits','misses','evictions','upload_bytes','cpu_pairs','direct_reads','fallback_reads','host_hits','demotions','concurrent','draft_filtered','draft_skipped')}
    total = d['hits']+d['misses']
    d['hit_fraction'] = round(d['hits']/total, 6) if total else None
    d['process_read_bytes'] = end[1]-start[1]
    return d

def measure(rt, codec, name, tokens, cap, kind, reference, snapshot):
    rt.mtp_stats_reset()
    pre = point(rt)
    start = time.perf_counter()
    # Save once on the first pass. Withhold the last prompt token so
    # every restore performs a valid prompt-to-hidden-state transition.
    fresh = snapshot is None
    if fresh:
        snapshot = rt.snapshot(tokens[:-1])
    stream = rt.stream_decode(tokens, cap, cap-2, snapshot=snapshot, bare_code=True)
    first = next(stream)
    ttft = time.perf_counter()-start
    mid = point(rt)
    emitted = [first]
    visible = None
    t0 = time.perf_counter()
    for packet in stream:
        emitted.append(packet)
        if visible is None and packet[0] >= 1000:
            visible = time.perf_counter() - start
    end = time.perf_counter()
    elapsed = end-t0
    post = point(rt)
    sequence = [int(p[0]) for p in emitted]
    answer = codec.decode_tokens([int(p[0]) for p in emitted if not p[1]])
    if len(sequence) < 3 or emitted[-1][2] == 3 or not answer.strip():
        raise RuntimeError(f'invalid decode for {name}: {sequence!r}')
    digest = hashlib.sha256(b''.join(t.to_bytes(4,'little') for t in sequence)).hexdigest()
    emit('sample', task=name, run=kind, prompt_len=len(tokens), positions=len(sequence),
         generated=len(sequence)-1, decode_seconds=elapsed, decode_tok_s=(len(sequence)-1)/elapsed,
         total_seconds=end-start, end_to_end_tok_s=len(sequence)/(end-start),
         visible_positions=sum(1000<=p[0]<262144 and not p[1] for p in emitted),
         reused_prefix=0 if fresh else len(snapshot.prefix), snapshot_bytes=snapshot.vram_bytes,
         first_position_s=ttft, first_visible_s=visible, stop_code=emitted[-1][2],
         prefill=delta(pre,mid), decode=delta(mid,post), mtp=rt.mtp_stats(), token_ids=sequence,
         token_sha256=digest, content=answer,
         matches_previous_maxq_text=answer==reference if reference is not None else None)
    return sequence, len(sequence)-1, elapsed, snapshot

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    add_memory_options(parser)
    parser.add_argument('--context',type=int,default=1024)
    parser.add_argument('--cap',type=int,default=514)
    parser.add_argument('--tasks',nargs='+',default=['py_rate_allow','rs_align_up','js_format_badge'])
    parser.add_argument('--repeats',type=int,default=1)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--compare-mtp',action='store_true', help='two extra speculative replays per prompt')
    mode.add_argument('--mtp-first',action='store_true', help='use MTP on the first pass and all repeats')
    parser.add_argument('--mtp-depth',type=int,default=3,choices=range(1,5))
    parser.add_argument('--dense-fp8',action='store_true')
    parser.add_argument('--headroom-gib',type=float,default=1.25)
    parser.add_argument('--references',type=Path)
    args=parser.parse_args()
    tasks=json.loads((NEMO/'tests/prompts/bench_prompts.json').read_text())
    if min(args.repeats,args.headroom_gib)<0 or args.cap<3:
        parser.error('invalid repetition count, headroom or token budget')
    if any(len(tasks[t]['tokens'])+args.cap>args.context for t in args.tasks):
        parser.error('prompt + cap exceeds context')
    refs={}
    if args.references:
        for row in map(json.loads,args.references.read_text().splitlines()):
            if row.get('event')=='bench10_generation' and row.get('variant')=='direct_bare':
                refs[row['task']]=row['content']
    memory=MemoryPolicy.from_args(args)
    codec=TekkenCodec(args.model/'tekken.json')
    depth=args.mtp_depth if (args.compare_mtp or args.mtp_first) else 0
    start=time.perf_counter()
    with Runtime(args.model,size=args.context, gpu=True,headroom_bytes=int(args.headroom_gib*2**30),
                 dense_fp8=args.dense_fp8,mtp_depth=depth, memory=memory) as rt:
        emit('loaded',weights=str(args.model),memory=asdict(memory),gpu=rt.gpu_stats(),
             context=args.context,cap=args.cap,load_seconds=time.perf_counter()-start)
        totals={}
        for name in args.tasks:
            prompt=tasks[name]['tokens']
            baseline=None
            snap=None
            runs=[('first',0)]+[('repeat',0)]*args.repeats
            if args.mtp_first:
                runs=[('mtp_first',depth)]+[('mtp_repeat',depth)]*args.repeats
            if args.compare_mtp: runs += [('mtp',depth), ('mtp_repeat',depth)]
            for kind,d in runs:
                rt.set_mtp(d)
                seq,n,secs,snap=measure(rt,codec,name,prompt,args.cap,kind,refs.get(name),snap)
                if baseline is None:
                    baseline=seq
                elif seq!=baseline:
                    raise AssertionError(f'{name} {kind}: greedy sequence differs from first pass')
                totals.setdefault(kind,[]).append((n,secs))
            snap.free()
        for key,items in totals.items():
            emit('summary',run=key, samples=len(items), positions=sum(i[0] for i in items),
                 median_decode_tok_s=statistics.median(n/sec for n,sec in items),
                 pooled_decode_tok_s=sum(i[0] for i in items)/sum(i[1] for i in items))
        emit('done', gpu=rt.gpu_stats())
if __name__=='__main__':
    if not __debug__: raise SystemExit("run without -O")
    main()
