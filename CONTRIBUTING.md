# Contributing to QALT-Spark

QALT-Spark is the Linux `aarch64` / NVIDIA DGX Spark (GB10, `sm_121a`) port of [`kea9997/QALT`](https://github.com/kea9997/QALT). For Windows x64-specific changes, please contribute upstream to [`kea9997/QALT`](https://github.com/kea9997/QALT).

Keep changes focused. Describe the expected behavior, observed result, and reproduction steps. Include a regression test for bug fixes. For performance changes, report the model and quantization, hardware, context capacity, cache state, routing preset, prompt and output lengths, and matching baseline. Separate prefill from decode and verify output quality / perplexity.

## Build and check (DGX Spark / Linux `aarch64`)

Follow the [installation steps](README.md#installation) from the repository root with CUDA 13.0 (`nvcc`, cuBLAS), CMake 3.24+, GCC/G++ (C++17), and Python 3.11+ (`numpy`, `regex`, `jinja2`).

```bash
./build_spark.sh
./qalt-spark.sh doctor

# Model-free Python & CPU tests
.venv/bin/python tests/guard.py
.venv/bin/python tests/spark_prefill.py
.venv/bin/python tests/decode_sampling.py

# Model-free C++ tests
g++ -std=c++17 -O2 -Isrc tests/prefill_ced.cpp -o build/prefill_ced && ./build/prefill_ced
g++ -std=c++17 -O2 -Isrc tests/prefill_cache.cpp -o build/prefill_cache && ./build/prefill_cache
g++ -std=c++17 -O2 -Isrc tests/decode_router.cpp -o build/decode_router && ./build/decode_router

# Model-free CUDA kernel parity tests (sm_121a)
nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/prefill_index.cu -lcublas -o build/prefill_index && ./build/prefill_index
nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/decode_q5.cu -o build/decode_q5 && ./build/decode_q5
nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/decode_attention.cu -o build/decode_attention && ./build/decode_attention
nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/spark_expert_i8.cu -o build/spark_expert_i8 && ./build/spark_expert_i8
nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/spark_index_i8.cu -o build/spark_index_i8 && ./build/spark_index_i8
nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/spark_fused.cu -o build/spark_fused && ./build/spark_fused
```

Report any skipped GPU or full-model tests explicitly. See [docs/SPARK_PREFILL.md](docs/SPARK_PREFILL.md) and [docs/SPARK_DECODE.md](docs/SPARK_DECODE.md) for full-model benchmark and perplexity evaluation commands.

## Keep the public tree portable

Never hardcode a workstation path, host alias, credential, process hook, or private endpoint. Resolve bundled files relative to the repository and use environment variables or local `qalt.json` for overrides. Keep examples relative and hooks empty. Keep weights, traces, prompts, snapshots, private launchers, and build output local. Check `git diff --cached` and `git status --short` before submitting. Extend the `.gitignore` allowlist deliberately for new source types. Preserve the [MIT license](LICENSE) and [ggml notice](src/LICENSE-ggml.txt), and document any new third-party terms.
