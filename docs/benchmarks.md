# Single-stream decode benchmarks

These measurements come from the development builds used to prepare Forge. Timings start after the first generated token. Median throughput takes the middle of the per-request rates. Pooled throughput divides all timed tokens by total decode time. Neither metric includes model loading, tokenization, prompt processing or network transport.

## NemoChonk Nano 95B A7B Preview

The native backend used the original four-shard checkpoint, MXFP4 experts, FP8 dense upload, BF16 KV, 1,024 positions and a 514-position generation limit. Each run started a new process and issued [ten distinct coding requests](../backends/nemochonk/tests/prompts/bench_prompts.json) with zero prefix reuse. The expert and OS caches could warm between requests.

| GPU and run | Median tok/s | Pooled tok/s | Including prefill, tok/s |
| --- | ---: | ---: | ---: |
| RTX 3090, selected profile | 96.20 | 94.56 | 37.10 |
| RTX 3090, new process | 99.06 | 95.81 | 37.35 |
| RTX 3090, reverse order | 99.18 | 96.15 | 37.36 |
| RTX PRO 6000 Blackwell Max-Q, same offload profile | 218.21 | 217.09 | 83.51 |
| RTX PRO 6000 Blackwell Max-Q, resident, MTP depth 3 | 401.45 | 403.04 | 327.97 |

The 3090 ran at 250 W with a Ryzen 9 7900 and local NVMe. Each run generated 1,540 positions including control and stop tokens, of which 1,530 were timed during decode. The first prompt in the repeat run decoded at 45.53 tok/s and reached 96.97 tok/s when placed last. All positions matched the earlier greedy control on that device.

The RTX PRO 6000 ran at 300 W. Each profile was tested once with 1,557 timed positions. Both matched its on-device control. Eight of ten answers agreed between GPUs. Each GPU passed nine coding tests and failed the same Python interval merge case.

### Run the 3090 profile

Read the [memory requirements](build.md#nemochonk) before running on a dedicated GPU. The two-draft profile uses 18,752 MiB for the GPU expert cache, 9,216 MiB for the host cache and eight I/O workers. The target model verifies the draft positions.

```bash
export MODEL="$HOME/models/NemoChonk"
tools/sprint_3090.sh quick2 bench
```

The benchmark emits JSON lines including the model path, prompts' token counts, generated text and token IDs. Keep raw output local and remove identifying details before sharing results.

## Qwen4 35B A3B

On the same 250 W RTX 3090 the GGUF plugin reached **118.60 tok/s median and 118.60 tok/s pooled** with UD-IQ2_XXS weights, a 512-position context, full layer offload and no speculative decoding. Peak device usage sampled every 400 ms was 11,131 MiB. Although the two files totalled 23.40 GB, llama.cpp kept the 11.52 GB per-layer embedding table in host memory through a file mapping.

A persistent process ran [three short coding prompts](../tools/coding-prompts.json) once for warm-up, followed by three measured rounds in rotating order. All nine measured replies reached 128 output tokens with thinking off. Each contributed 127 timed decode steps. The prompts occupied 41–44 tokens. No coding quality score was collected. These results describe a short context.

```bash
python3 tools/bench_gguf.py "$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-GGUF" --cuda
```

The script prints individual timings and a summary. Check that all replies reached the cap before comparing runs. To test on CPU, omit `--cuda`. For changes to the engine, report the checkpoint revision, exact quantization, GPU, power limit, context allocation, actual prompt length and whether outputs match.
