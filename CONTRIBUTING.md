# Contributing to QALT

Keep a change focused. Describe the behavior you expected, the observed result and how to reproduce it. Include a regression test for a bug. For performance changes, report the model and quantization, GPU, context capacity, cache state, routing preset, prompt and output lengths, and the matching baseline. Separate prefill from decode and check output quality.

## Build and check

Follow the [Windows setup](README.md#quick-start). Run from the repository root in an x64 MSVC shell with CUDA 13, cuBLAS and Rust available. Use Python 3.12 with `regex`, `numpy` and `jinja2`.

```powershell
.\setup.ps1 -Build
.\qalt.cmd doctor
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 tests/guard.py
& $py -X utf8 tests/universal.py
& $py -X utf8 tests/qwen_turbo.py
.\tests\build-numeric.cmd
.\bin\numeric.exe
```

The guard checks 66 rejected argument combinations. The universal test reads the built DLL and checks for SM 86, 89 and 120. The numeric script compiles [tests/numeric.cu](tests/numeric.cu) for SM 120. To run it, set `CUDA_PATH` or `TOOLCHAIN` in the same shell and provide the 1017 Q8_0 DSpark GGUF in the IQ1_M pack or pass its path to the executable. Report skipped GPU or model tests explicitly. Linux currently builds a [CUDA probe](docs/LINUX_MULTIGPU.md) only.

## Keep the public tree portable

Never hardcode a workstation path, drive, credential, process hook or private endpoint. Resolve bundled files relative to the repository and use environment variables or local `qalt.json` for overrides. Keep examples relative and hooks empty. Keep weights, traces, prompts, snapshots, private launchers and build output local. Check `git diff --cached` and `git status --short` before submitting. Extend the allowlist deliberately for new source types. Preserve the [ggml notice](src/LICENSE-ggml.txt) and document any new third-party terms.
