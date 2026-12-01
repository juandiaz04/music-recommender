# Environment

## Which Python

**Python 3.14.** It is the most recent version where every dependency has a wheel.

The binding constraint is `implicit`, the ALS library the original work used. Version
0.7.3 (May 2026) publishes wheels for **cp39 – cp314**, including `win_amd64`. There is
no `cp315` wheel, and building it from source needs a C++ toolchain — which is why the
pipeline also ships a pure-numpy ALS backend that runs anywhere.

Everything else (numpy 2.5, pandas 3.1, scipy 1.18, matplotlib 3.11) supports 3.14.

## GPU, with CUDA 13

`implicit`'s GPU extra depends on `rmm-cu13` (RAPIDS Memory Manager built for CUDA 13),
which matches your driver exactly. Two things to know:

- It requires **Python ≥ 3.11**, and its wheels are `cp311-abi3`, i.e. stable ABI — so a
  single wheel covers 3.11 through 3.14.
- **The wheels are manylinux only.** RAPIDS does not publish Windows builds, so GPU
  acceleration needs Linux or WSL2. On native Windows `implicit` still works, just on CPU
  with OpenMP.

GPU is optional. CPU `implicit` is multithreaded and will factorise the full
464,573-user matrix in minutes; the GPU mainly helps if you sweep many hyperparameters.

## Install

### Conda (recommended)

conda-forge ships `implicit` 0.7.3 for Python 3.10–**3.15**, further than PyPI, and it
provides the GPU build through the `implicit-proc` selector.

```bash
conda env create -f environment.yml          # CPU, any platform
conda env create -f environment-gpu.yml      # GPU, Linux only
conda activate music-recsys
python run_pipeline.py
```

Check the GPU actually came through:

```bash
python -c "import implicit.gpu as g; print('CUDA:', g.HAS_CUDA() if callable(g.HAS_CUDA) else g.HAS_CUDA)"
```

**Do not write `print(implicit.gpu.HAS_CUDA)` without the parentheses.** In implicit
0.7.x `HAS_CUDA` is a *function*, so that prints a function object — which is truthy, and
therefore reports a GPU on machines that have none. An earlier version of this file had
exactly that mistake.

The more reliable check is to make the run itself refuse to proceed:

```bash
python run_factor_curve.py --gpu yes --factors 48
```

`--gpu yes` aborts if CUDA is unavailable. `--gpu auto` (the default) uses it when
present. This matters because the 464,573-user run was launched inside the
`music-recsys-gpu` environment and still took the CPU path: `als_fit` never passed
`use_gpu`, so implicit used its class-level default, and the only sign was a warning
about OpenBLAS thread counts. Both halves of that are now fixed — the flag is explicit,
and the backend prints what it resolved to before any work starts.

## BLAS threads

implicit's CPU solver parallelises over users with its own OpenMP pool, and each worker
then calls BLAS on one small `f × f` system. If BLAS also spawns a pool, the two
multiply — 20 implicit workers × 20 OpenBLAS threads oversubscribes the machine — and
implicit warns about it. The pipeline now holds BLAS to one thread **around the fit
only**, via `threadpoolctl`, because the rest of the work wants the opposite: scoring is
one large `U_chunk @ V.T` and the numpy ALS backend batches thousands of systems into
single `solve` calls, both of which are large enough to benefit from threaded BLAS.

If `threadpoolctl` is missing the pipeline warns and continues unthrottled. The
environment files now include it. The blunt alternative, if you cannot install it, is to
set the variable **before** starting Python — BLAS reads it when numpy first loads, so
setting it afterwards does nothing:

```bash
OPENBLAS_NUM_THREADS=1 python run_pipeline.py
```

## Capacity curve

`run_factor_curve.py` sweeps `n_factors` from 2 upwards and reports MAP@20, NDCG@20 and
the diversity metrics at each value, so you can see where accuracy saturates instead of
assuming it:

```bash
python run_factor_curve.py --history "data/kaggle/User Listening History.csv"
```

The default grid is `2,4,8,16,24,32,48,64,96,128,192,256,384,600`. Plain ALS (`alpha = 0`)
uses a fully vectorised path; to measure the hybrid trade-off as a function of capacity,
which is the point of the exercise, add the alphas explicitly and restrict the grid,
because that path loops per user:

```bash
python run_factor_curve.py --alphas 0,1.0 --factors 48,128,600 --tag hybrid
```

### Linux with CUDA 13 (GPU)

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-gpu.txt
python -c "import implicit; print(implicit.__version__); import implicit.gpu; print('GPU:', implicit.gpu.HAS_CUDA)"
```

### Windows or CPU-only

```powershell
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### No compiler, any Python (including 3.15)

```powershell
pip install -r requirements-core.txt
```

The pipeline then uses the built-in numpy backend. Nothing else changes.

## Backends

`src/recsys.als_fit(..., backend=...)` takes:

| value | behaviour |
|---|---|
| `"auto"` (default) | `implicit` if importable, else numpy |
| `"implicit"` | force the compiled library; raises if missing |
| `"numpy"` | force the portable implementation |

**Run both once and compare.** The two backends initialise differently and converge to
different local optima, so MAP/NDCG will not match to the last digit. If the ranking
conclusions differ between them, that is a finding about the stability of the result,
not a bug — and worth knowing before putting numbers in the manuscript. Using
`implicit` is preferable for the paper, because it removes "did you implement ALS the
same way?" as a confound when comparing against the original results.

## Scale

The reduced interaction file shipped in `data/` has 247 users. The original work used
**464,573 users and 25.5 M events**, which live in the Kaggle dataset
`undefinenull/million-song-dataset-spotify-lastfm` and are *not* in the GitHub
repository — only `Music Info.csv` is. Download `User Listening History.csv` from there
and point `run_pipeline.py` at it.

At that scale, use `backend="implicit"`. The numpy backend batches users by interaction
count and is correct to 1e-13 against the reference implementation, but it is not
competitive with compiled multithreaded code on a matrix that size.
