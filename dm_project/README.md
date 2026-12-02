# SHADE feature-interaction experiment

All new experiment code and generated outputs belong in this folder. The original
SHADE source and paper experiment datasets are read-only inputs.

## Environment

From the repository root in PowerShell:

```powershell
winget install --id Python.Python.3.12 --exact --scope user
$python = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
& $python -m venv 'dm_project\.venv'
& 'dm_project\.venv\Scripts\python.exe' -m pip install -r 'dm_project\requirements.txt'
```

The current host has an Intel integrated GPU; CUDA is unavailable, so PyTorch
uses the CPU. Keep the environment inside `dm_project\.venv`.

## Verify and run

```powershell
& 'dm_project\.venv\Scripts\python.exe' -m unittest discover -s dm_project -p 'test_*.py'
& 'dm_project\.venv\Scripts\python.exe' 'dm_project\run_experiment.py' --datasets Synth_low Synth_high --seeds 0
```

The full run defaults to ten seeds and all five datasets:

```powershell
& 'dm_project\.venv\Scripts\python.exe' 'dm_project\run_experiment.py'
```

Results, configuration, and per-run labels are saved under `dm_project\results`.
Completed dataset/model/seed runs are skipped on restart. The TCGA CSV is read
directly from its existing zip archive, without extracting a duplicate into the
original experiment folder.

The original repository dependency `clustpy` requires compiling a native
extension. The isolated experiment runner implements the SHADE training loss
locally and uses scikit-learn's OpenML loader for HAR and Pendigits, so the
experiment environment does not need that compiler toolchain.

The primary comparison uses interaction rank 16 and sparse coefficient
`gamma=1e-4`, fixed across datasets. DCSI is calculated on a deterministic
sample of at most 2,000 observations per seed to keep its quadratic memory use
bounded; `dcsi_sample_size` is recorded with each run.
