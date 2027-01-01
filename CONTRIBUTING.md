# Contributing to Forge

Start with the [build guide](docs/build.md). Keep a change focused on one backend or one shared interface. A useful bug report includes a small reproducer, expected and actual behaviour, exact build flags and a model identifier. Do not upload weights, credentials, private prompts or machine paths.

## Tests

For a quick CPU check, use a clean checkout with the Blood compiler installed.

```bash
./build.sh
python3 tests/validation.py
./forge --logo | cmp - brand/forge.txt
```

The native tests build small dense and mixture-of-experts checkpoints locally. For numerical comparison with Transformers, set up a Python virtual environment. [requirements-test.txt](requirements-test.txt) records the tested package versions. Install a PyTorch build appropriate for your machine.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-test.txt
./test.sh
```

- Set `MODEL` to a native Qwen3-0.6B directory for real tokenizer, generation and HTTP tests.
- Pass `--with-gguf` with `LLAMA_SRC` and `LLAMA_BIN` set to exercise single-file and split Llama fixtures. Set `QWEN_GGUF` to a local Qwen GGUF for HTTP checks.
- Pass `--with-nemo` with `TEKKEN` set to the original `tekken.json` beside `params.json`. The generated fixtures use that tokenizer and model metadata. They need no 95B weights.
- Add `--cuda` on a suitable idle GPU. For NemoChonk, follow a successful CUDA test build with `./test_offload.sh` to check cache eviction, offload and speculative rollback at all three KV precisions.

The NemoChonk build checks a source manifest. If you edit that backend, review the diff and regenerate the list from the backend directory before testing.

```bash
cd backends/nemochonk
git ls-files -z -- build.sh engine native tests tools | sort -z | xargs -0 sha256sum > SOURCE.sha256
sha256sum -c SOURCE.sha256
```

Include the tests you ran in the pull request. For performance changes, include matching inputs, output checks and [timing details](docs/benchmarks.md). State which configurations remain untested.
