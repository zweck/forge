"""Launch the v4 executable on a private socket. No serving port is exposed."""
from pathlib import Path
import json, os, subprocess, sys, tempfile
from server_verify import _http_req, _wait_ready, _stop_server, UnixHTTPConnection

base=Path(__file__).resolve().parents[3]
with tempfile.TemporaryDirectory() as d:
    sock=Path(d)/'nemo.sock'
    args=[str(base/'build/blood'),'serve',str(base/'tests/nemochonk'),'--synthetic-gpu',
          '--tekken',str(Path(sys.argv[1]).resolve()),'--unix-socket',str(sock),
          '--dense-fp8','--mtp','--mtp-draft-vocab','0','--context','128',
          '--headroom-gib','0.25','--prefix-cache-mib','80','--cache-stride','0',
          '--cache-min-tokens','2','--kv-bits','4','--expert-cache-mib','160',
          '--cpu-expert-layers','1','--no-warmup']
    p=subprocess.Popen(args,env=dict(os.environ,PY=sys.executable),stderr=subprocess.PIPE)
    def connect(): return UnixHTTPConnection(str(sock))
    try:
        info=_wait_ready(connect,p,timeout=90)
        assert info['gpu']['kv_bits']==4 and info['gpu']['experts']['capacity']==50
        assert info['gpu']['experts']['cpu_layers']==1 and info['gpu']['graphs'] is False
        query={'messages':[{'role':'system','content':'def f(x, y):\n    return x + y\n'},
                           {'role':'user','content':'x + y'}],
               'max_tokens':8, 'enable_thinking':False, 'reasoning_effort':'none',
               'bare_code':True,'prefix_cache':True,'return_token_ids':True}
        status,cold=_http_req(connect,'POST','/v1/chat/completions',body=query)
        assert status==200 and not cold['blood']['cache_hit'],cold
        status,events=_http_req(connect,'POST','/v1/chat/completions',body=dict(query,stream=True,
                                 stream_options={'include_usage':True}),stream=True)
        assert status==200 and events[-1]=='[DONE]'
        warm=events[-2]['blood']
        assert warm['cache_hit'] and warm['token_ids']==cold['blood']['token_ids']
        _,after=_http_req(connect,'GET','/health')
        stats=after['gpu']['experts']
        assert stats['evictions']>0 and stats['cpu_pairs']>0
        print(json.dumps(dict(reused=warm['reused_tokens'],same_token_ids=True,stats=stats)))
    finally:
        rc=_stop_server(p)
        if rc: print(p.stderr.read().decode(),file=sys.stderr)
    assert rc==0 and not sock.exists()
