# EAGLE draft experiments (upstream Windows archive)

> **Note for DGX Spark users:** EAGLE draft heads are disabled by default on DGX Spark (`eagle_path: null`), where ~80% GPU expert residency + Prompt Lookup outperforms speculative drafting. This directory and the Windows PowerShell commands below are preserved from upstream [`kea9997/QALT`](https://github.com/kea9997/QALT) for reference.

The commands below document the original 1017 experiment. The public tree contains source only. Supply your own licensed corpus, evaluation records and model assets. The 1214 runtime uses a separate matching trio of files, `eagle_1214.bin`, `shortlist_1214.i32` and `training_1214.json`.

## Wave 2 / 8A

Run from the QALT root. The project build and packed IQ2_XS installation must already exist. Keep the saved experiment intact. The historical build and capture commands below assume new output paths and an unused run tag. Use a separate output directory or a fresh experiment copy for a new training run. The trainer pins the corpus digest for this experiment, including Windows line endings. Never run Python with -O because integrity checks use assertions.

## Build and capture

```powershell
$env:PYTHONUTF8='1'
uv venv eagle/.venv --python 3.12
uv pip install --python eagle/.venv torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python eagle/.venv numpy==2.5.5 regex==2026.12.10
.\eagle\build.cmd
.\eagle\build.cmd head
$py='eagle/.venv/Scripts/python.exe'
.venv/Scripts/python -c "import sys,subprocess,json; sys.path.insert(0,'src');import goal40; subprocess.run([sys.executable,'src/text.py','--session','s8a-ref','--trace','--quant','IQ2_XS','--tokens','960','--dump-hidden','eagle/eval.raw'],input=json.dumps(goal40.QUESTIONS).encode(),check=True,stdout=subprocess.DEVNULL)"
.venv/Scripts/python tests/verify.py s5-release-061348-761552 s8a-ref
.venv/Scripts/python src/text.py --smoke --quant IQ2_XS --dump-hidden eagle/smoke.raw
& $py eagle/extract.py --eval-tag s8a-ref --dump-prefill eagle/eval_unseen.bin
& $py eagle/extract.py --smoke --dump-prefill eagle/smoke.bin
& $py eagle/corpus.py
& $py eagle/extract.py --train --dump-prefill eagle/train_hidden.bin
```

The Python entry point validates the package, feeds length-prefixed text token ID vectors to prefill.exe and attaches sequence and next-token metadata. Document lengths are limited to 1,024 positions. All documents are processed layer by layer, in groups of up to eight consecutive positions per document. Temporary residual and timeline memory scales with document count and total tokens. A larger corpus may need multiple passes. The low-level executable writes the production hidden row format only. The final Python format adds three int32 fields. See extract.row for the layout.

## Training and measurement

```powershell
& $py eagle/check.py
& $py -u eagle/train_eagle.py
& $py eagle/latency.py
& $py eagle/evaluate.py
& $py eagle/replay.py
& $py eagle/report.py
```

Wait for each process to exit successfully before launching the next GPU job. The training script consumes only the general dump and corpus with the frozen target weights. It stores the best general-validation checkpoint in eagle_v1.bin. The first 4 KiB describe tensor names, shapes and byte offsets as JSON. See model.restore for the reference loader.

latency.py uses fixed-length single-query CUDA graphs. evaluate.py runs all independent starting positions in parallel with a causal mask. Small floating point differences between batched attention and batch-one inference are possible. replay.py runs the real verifier with the shortlist dynamic K=3 predictions saved by evaluate.py. It never places draft tokens in the committed stream without verification. Its estimate omits live draft integration costs.

Check the experiment with `.venv/Scripts/python tests/guard.py`, `.venv/Scripts/python tests/hidden.py` and `.venv/Scripts/python scratch_diag/s5_integrity.py`. The last command performs full read-only checksums of both expert banks, core, Engram and DSpark.

The original examples are in korean.txt and corpus.py. Python standard library snippets are identified by their CPython source lines. See the [Python license](https://docs.python.org/3/license.html) before redistributing any extracts.
