"""BLAS threading and GPU selection for the ALS backend.

Import this module BEFORE numpy. `limit_blas_threads()` works by setting
environment variables, and the BLAS libraries read those once, when they are first
loaded -- which happens on `import numpy`. Setting them afterwards is silently
ignored, so the order matters.
"""
from __future__ import annotations

import contextlib
import os
import warnings

_BLAS_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def limit_blas_threads(n: int = 1) -> dict:
    """Pin the BLAS thread pool globally. BLUNT -- prefer `blas_single_thread()`.

    Only for machines without threadpoolctl, where the environment variables are the
    only lever. It is a poor fit for this pipeline because it also throttles the parts
    that genuinely want threaded BLAS (see `blas_single_thread`).
    """
    before = {v: os.environ.get(v) for v in _BLAS_VARS}
    for v in _BLAS_VARS:
        os.environ.setdefault(v, str(n))
    return {v: (before[v], os.environ[v]) for v in _BLAS_VARS}


@contextlib.contextmanager
def blas_single_thread(active: bool = True):
    """Hold BLAS to one thread inside this block only.

    `implicit`'s CPU solver parallelises OVER USERS with its own OpenMP pool, and each
    worker then calls BLAS on one small f x f system. If BLAS also spawns a pool the two
    multiply -- 20 implicit workers x 20 OpenBLAS threads oversubscribes the machine and
    the threads fight for cores instead of working. implicit warns about this explicitly,
    and the warning in the 464,573-user run was not cosmetic. Small matrices do not
    benefit from threaded BLAS anyway: at f = 48 a 48 x 48 solve is far too small to
    amortise waking a thread pool.

    The limit is scoped rather than global because the rest of the pipeline wants the
    opposite. Scoring is one big `U_chunk @ V.T` -- 512 x 30,201 x f -- and the numpy ALS
    backend batches thousands of systems into single `np.linalg.solve` calls. Both are
    large enough that threaded BLAS is a real speed-up, so pinning the whole process to
    one thread would trade a win in the fit for a loss everywhere else.
    """
    if not active:
        yield False
        return
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        warnings.warn(
            "threadpoolctl is not installed, so the BLAS thread pool cannot be limited "
            "around the ALS fit. On a many-core machine this can dominate the runtime. "
            "Install it (`conda install threadpoolctl`), or export OPENBLAS_NUM_THREADS=1 "
            "before starting Python -- the variables are read when numpy first loads, so "
            "setting them later has no effect.", RuntimeWarning, stacklevel=2)
        yield False
        return
    with threadpool_limits(limits=1, user_api="blas"):
        yield True


def cuda_available() -> tuple[bool, str]:
    """(has_cuda, explanation). Never raises.

    `implicit.gpu.HAS_CUDA` is a CALLABLE in implicit 0.7.x, not a bool. That matters:
    `print(implicit.gpu.HAS_CUDA)` prints a function object, which is TRUTHY, so the
    usual one-liner check reports a GPU on machines that have none. Both forms are
    handled here.
    """
    try:
        import implicit                      # noqa: F401
    except ImportError as e:
        return False, f"implicit not installed ({e})"
    try:
        import implicit.gpu as igpu
    except ImportError as e:
        return False, f"implicit installed without the GPU module ({e})"
    flag = getattr(igpu, "HAS_CUDA", False)
    try:
        has = bool(flag() if callable(flag) else flag)
    except Exception as e:                   # pragma: no cover
        return False, f"HAS_CUDA raised {e!r}"
    if has:
        return True, "implicit.gpu.HAS_CUDA() is True"
    return False, ("implicit.gpu.HAS_CUDA() is False -- this build has no CUDA support. "
                   "On conda-forge the GPU build is selected with the `implicit-proc` "
                   "package: `implicit-proc=*=gpu`. The RAPIDS wheels it needs are "
                   "manylinux only, so native Windows is always CPU.")


def resolve_gpu(want: str) -> tuple[bool, str]:
    """Turn --gpu auto|yes|no into a decision, failing loudly on 'yes'.

    The point of 'yes' is that a silent fall back to CPU is the failure mode that cost
    us a run: the 464,573-user job was launched in a GPU environment, took the CPU path,
    and only said so in a warning about OpenBLAS thread counts.
    """
    has, why = cuda_available()
    if want == "no":
        return False, "CPU (requested)"
    if want == "yes":
        if not has:
            raise SystemExit(f"--gpu yes but CUDA is unavailable.\n  {why}")
        return True, f"GPU ({why})"
    return (has, f"GPU ({why})") if has else (False, f"CPU ({why})")


def describe(gpu: bool | None = None) -> str:
    lines = []
    try:
        import implicit
        lines.append(f"implicit {implicit.__version__}")
    except ImportError:
        lines.append("implicit not installed -- the numpy backend will be used")
    has, why = cuda_available()
    lines.append(f"CUDA available: {has}  ({why})")
    if gpu is not None:
        lines.append(f"ALS will run on: {'GPU' if gpu else 'CPU'}")
    lines.append("BLAS threads: " + ", ".join(
        f"{v.split('_')[0]}={os.environ.get(v, 'unset')}" for v in _BLAS_VARS[:3]))
    try:
        from threadpoolctl import threadpool_info
        for p in threadpool_info():
            lines.append(f"  {p.get('internal_api')} {p.get('version')}: "
                         f"{p.get('num_threads')} threads")
    except ImportError:
        lines.append("  (install threadpoolctl for a runtime thread-pool report)")
    return "\n".join(lines)
