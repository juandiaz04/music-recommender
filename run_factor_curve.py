"""Capacity curve: ranking accuracy and diversity as a function of `n_factors`.

WHY THIS EXISTS
---------------
The alpha sweep in `run_pipeline.py` was run at 48 factors and reports MAP@20 = 0.081,
while the manuscript reports 0.181 at 600. That gap invites a specific objection, and it
is not about reproducibility:

    ALS of rank f keeps only the f highest-variance directions of the interaction
    matrix, and the leading direction of a play-count matrix is POPULARITY. So a
    low-rank model is close to "popularity plus coarse genre" by construction, and will
    concentrate on well-known artists. That is exactly the behaviour the alpha sweep
    measured (artists@20 = 12.6, artist coverage = 0.26) and exactly the behaviour the
    content-based term then appears to fix. With enough capacity, plain ALS could
    already represent niche taste, and the hybrid's coverage gain would shrink or
    vanish -- making it an artefact of an under-parameterised baseline.

A single 600-factor run answers "do you match the paper?" but not that objection. A
curve does: if MAP and the diversity metrics have flattened by f = 128, then 600 cannot
behave qualitatively differently and the alpha conclusions are safe. If they are still
climbing, the sweep has to be redone at the higher capacity.

The grid therefore starts at f = 2 -- far below anything useful -- so the shape of the
curve, and hence where it saturates, is visible rather than assumed.

WHAT IT MEASURES
----------------
Per f, with plain ALS (alpha = 0): MAP@20 and NDCG@20 on validation AND test, distinct
artists@20, ILD, Pielou evenness, artist coverage and catalogue coverage. Diversity is
included because the capacity question is really a question about diversity.

Pass `--alphas 0,1.0` to also re-rank through the energy-quota pool at each f and get
the hybrid's cost and coverage gain AS A FUNCTION OF CAPACITY. That is the direct test
of the objection above, and it is much slower: budget it for a few f values.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Must precede numpy so the BLAS variables are in place if the fallback is needed.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import perf                                            # noqa: E402

import numpy as np                                              # noqa: E402
import pandas as pd                                             # noqa: E402
import matplotlib                                               # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402

from src import data, recsys                                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
REP = os.path.join(HERE, "reports")
os.makedirs(REP, exist_ok=True)

K = 20
POOL = 300
MIN_PER_BAND = 5
CHUNK = 512
DEFAULT_GRID = "2,4,8,16,24,32,48,64,96,128,192,256,384,600"
PAPER_MAP = 0.181
PAPER_FACTORS = 600

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--history",
                default=os.path.join(DATA, "kaggle", "User Listening History.csv"))
ap.add_argument("--factors", default=DEFAULT_GRID, metavar="LIST",
                help="comma-separated grid (default: " + DEFAULT_GRID + ")")
ap.add_argument("--alphas", default="0", metavar="LIST",
                help="hybrid weights to evaluate at each f. '0' (default) uses a fast "
                     "vectorised path. Any other value forces the per-user pool path, "
                     "which is far slower but matches run_pipeline.py exactly.")
ap.add_argument("--max-users", type=int, default=None)
ap.add_argument("--min-tracks", type=int, default=6)
ap.add_argument("--seed", type=int, default=147369)
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--backend", default="auto", choices=["auto", "implicit", "numpy"])
ap.add_argument("--gpu", default="auto", choices=["auto", "yes", "no"],
                help="'yes' aborts if CUDA is unavailable instead of falling back to "
                     "the CPU silently -- which is how the 464,573-user run was lost.")
ap.add_argument("--tag", default="", help="suffix for the output filenames")
args = ap.parse_args()

GRID = sorted({int(x) for x in args.factors.split(",") if x.strip()})
ALPHAS = [float(x) for x in args.alphas.split(",") if x.strip()]
FAST = ALPHAS == [0.0]
USE_GPU, GPU_WHY = perf.resolve_gpu(args.gpu)


def banner(t):
    print("\n" + "=" * 72 + "\n" + t + "\n" + "=" * 72, flush=True)


banner("BACKEND")
print(perf.describe(gpu=USE_GPU))
print("decision: " + GPU_WHY)
if args.backend == "numpy" and USE_GPU:
    print("note: --backend numpy ignores the GPU; only `implicit` has a CUDA solver.")

banner("DATA")
B = data.prepare(args.history, DATA, min_tracks=args.min_tracks,
                 max_users=args.max_users, seed=args.seed)
ART_CODE, ART_UNIQ = pd.factorize(B.artist)
N_USERS, N_TRACKS = B.R.shape
print(f"grid: {GRID}")
print(f"alphas: {ALPHAS}  ({'fast vectorised' if FAST else 'per-user pool'} path)")


# ------------------------------------------------------------------- scoring
TIE_ROWS = [0]          # how many users' lists needed the scalar tie-break fallback


def _top_k_chunk(U, V, start, stop):
    """Top-K per user for plain ALS, excluding played tracks, ties broken by index.

    Vectorised over the chunk, because the per-user Python loop is what made the full
    run expensive and this script pays that cost once per grid point.

    Determinism needs two things. WITHIN the selected K, ordering is by descending score
    then ascending index, which `lexsort` does along the row axis. AT the boundary,
    `argpartition` returns an arbitrary member of a tie block straddling position K, so
    rows where the K-th and (K+1)-th scores are equal are redone with the scalar
    `recsys.top_k`. That fallback is rare at full scale (cold tracks are what create the
    ties) and the count is reported, so "it never happened" is checked rather than
    assumed.
    """
    S = U[start:stop] @ V.T
    for j, ui in enumerate(range(start, stop)):
        S[j, B.R[ui].indices] = -np.inf

    part = np.argpartition(-S, K, axis=1)[:, :K + 1]
    vals = np.take_along_axis(S, part, 1)
    ordr = np.lexsort((part, -vals), axis=1)
    cand = np.take_along_axis(part, ordr, 1)
    sel = cand[:, :K]
    # boundary tie: K-th and (K+1)-th scores equal -> the SET is not determined
    cv = np.take_along_axis(S, cand, 1)
    amb = np.flatnonzero(cv[:, K - 1] == cv[:, K])
    for j in amb:
        sel[j] = recsys.top_k(S[j], K)
    TIE_ROWS[0] += len(amb)
    return sel


def _accumulate(rec, start, stop, acc):
    """Fold one chunk of K-length lists into the running metric totals.

    Everything here is vectorised over the chunk. The per-user Python loop in
    run_pipeline.py was the dominant cost of the full run, and this script pays that
    cost once per point on the grid, so it is worth avoiding.
    """
    rows = np.arange(stop - start)
    # ---- accuracy (leave-one-out: one held track per user, so AP = 1/rank)
    for ix, key in ((B.val_ix[start:stop], "v"), (B.test_ix[start:stop], "t")):
        valid = ix >= 0
        acc["n_" + key] += int(valid.sum())
        hit = rec == ix[:, None]
        got = hit.any(1) & valid
        rank = np.argmax(hit, axis=1)[got] + 1
        acc["ap_" + key] += float((1.0 / rank).sum())
        acc["nd_" + key] += float((1.0 / np.log2(rank + 1)).sum())
    # ---- ILD: mean pairwise euclidean distance in standardised feature space
    Z = B.features[rec]                                  # (chunk, K, n_feats)
    d = np.sqrt(np.maximum(((Z[:, None] - Z[:, :, None]) ** 2).sum(-1), 0.0))
    iu = np.triu_indices(K, 1)
    acc["ild"] += float(d[:, iu[0], iu[1]].mean(1).sum())
    # ---- distinct artists and Pielou evenness, from run lengths of the sorted codes
    A = np.sort(ART_CODE[rec], axis=1)
    new = np.ones_like(A, dtype=bool)
    new[:, 1:] = A[:, 1:] != A[:, :-1]
    n_art = new.sum(1)
    acc["art"] += float(n_art.sum())
    grp = np.cumsum(new, axis=1) - 1
    C = np.zeros((len(rows), K))
    np.add.at(C, (rows[:, None], grp), 1.0)
    p = C / K
    H = -np.where(p > 0, p * np.log(np.maximum(p, 1e-12)), 0.0).sum(1)
    acc["eve"] += float(np.where(n_art > 1, H / np.log(np.maximum(n_art, 2)), 0.0).sum())
    acc["n"] += len(rows)
    # ---- coverage, as boolean masks rather than Python sets
    acc["seen_art"][ART_CODE[rec].ravel()] = True
    acc["seen_trk"][rec.ravel()] = True


def _new_acc():
    return dict(ap_v=0.0, nd_v=0.0, n_v=0, ap_t=0.0, nd_t=0.0, n_t=0,
                art=0.0, ild=0.0, eve=0.0, n=0,
                seen_art=np.zeros(len(ART_UNIQ), bool),
                seen_trk=np.zeros(N_TRACKS, bool))


def _finish(acc, f, alpha, secs):
    return dict(factors=f, alpha=alpha,
                val_MAP=acc["ap_v"] / max(acc["n_v"], 1),
                val_NDCG=acc["nd_v"] / max(acc["n_v"], 1),
                test_MAP=acc["ap_t"] / max(acc["n_t"], 1),
                test_NDCG=acc["nd_t"] / max(acc["n_t"], 1),
                artists20=acc["art"] / max(acc["n"], 1),
                ILD=acc["ild"] / max(acc["n"], 1),
                evenness=acc["eve"] / max(acc["n"], 1),
                artist_cov=int(acc["seen_art"].sum()) / B.n_artists_total,
                cat_cov=int(acc["seen_trk"].sum()) / N_TRACKS,
                fit_seconds=secs)


def evaluate(U, V, secs):
    """One row per alpha. Fast path when only plain ALS is asked for.

    For alpha = 0 the two paths agree exactly, so the fast path is not an
    approximation: `build_pool` takes the top `pool_size` by score and only then tops up
    the sparse energy bands with tracks from further down the ranking, so the best K of
    the pool are the best K of the catalogue whenever K < pool_size.
    """
    f = U.shape[1]
    if FAST:
        acc = _new_acc()
        for s in range(0, N_USERS, CHUNK):
            e = min(s + CHUNK, N_USERS)
            _accumulate(_top_k_chunk(U, V, s, e), s, e, acc)
        return [_finish(acc, f, 0.0, secs)]

    accs = {a: _new_acc() for a in ALPHAS}
    for s in range(0, N_USERS, CHUNK):
        e = min(s + CHUNK, N_USERS)
        S = U[s:e] @ V.T
        for j, ui in enumerate(range(s, e)):
            pool, _ = recsys.build_pool(S[j], B.energy, B.R[ui].indices,
                                        pool_size=POOL, min_per_band=MIN_PER_BAND)
            base = S[j][pool]
            base = (base - base.min()) / (base.max() - base.min() + 1e-9)
            bonus = B.profile[ui][B.cluster[pool]]
            for a in ALPHAS:
                # Same tie-break rule as the fast path: descending combined score, then
                # ascending TRACK index (not position in the pool), so the two agree.
                rec = recsys.top_k_of(pool, base + a * bonus, K)
                _accumulate(rec[None, :], ui, ui + 1, accs[a])
    return [_finish(accs[a], f, a, secs) for a in ALPHAS]


# ---------------------------------------------------------------- the sweep
banner("CAPACITY SWEEP")
rows, t_all = [], time.time()
Rw = recsys.bm25_weight(B.R)
for f in GRID:
    t0 = time.time()
    U, V = recsys.als_fit(Rw, n_factors=f, reg=1.0, alpha_conf=9.0,
                          n_iter=args.iters, seed=args.seed,
                          backend=args.backend, use_gpu=USE_GPU)
    fit_s = time.time() - t0
    TIE_ROWS[0] = 0
    out = evaluate(np.ascontiguousarray(U, float), np.ascontiguousarray(V, float), fit_s)
    for r in out:
        r["tie_break_users"] = TIE_ROWS[0]
    rows.extend(out)
    if TIE_ROWS[0]:
        print(f"  f={f:>4}  NOTE: {TIE_ROWS[0]:,} of {N_USERS:,} lists "
              f"({TIE_ROWS[0] / N_USERS * 100:.1f} %) had a score tie straddling "
              f"position {K}; resolved by ascending track index. Tracks with no "
              f"training interactions get a zero item factor and so score exactly 0.")
    for r in out:
        print(f"  f={f:>4}  alpha={r['alpha']:<4g}  val MAP {r['val_MAP']:.5f}  "
              f"test MAP {r['test_MAP']:.5f}  artists@20 {r['artists20']:5.2f}  "
              f"ILD {r['ILD']:.3f}  art.cov {r['artist_cov']:.4f}  "
              f"[fit {fit_s:5.1f}s, total {time.time() - t0:6.1f}s]", flush=True)
    del U, V

CV = pd.DataFrame(rows)
tag = ("_" + args.tag) if args.tag else ""
CV.to_csv(os.path.join(REP, "factor_curve" + tag + ".csv"), index=False)

# ------------------------------------------------------------ where it saturates
banner("SATURATION")
base = CV[CV.alpha == 0.0].sort_values("factors")
peak = float(base.test_MAP.max())
f_peak = int(base.loc[base.test_MAP.idxmax(), "factors"])
SUM = dict(config={k: str(v) for k, v in vars(args).items()},
           gpu_decision=GPU_WHY, data=B.info, grid=GRID, alphas=ALPHAS,
           peak_test_MAP=peak, peak_factors=f_peak,
           paper_MAP=PAPER_MAP, paper_factors=PAPER_FACTORS,
           tie_break_users_max=int(CV.tie_break_users.max()) if "tie_break_users" in CV else 0,
           n_users=int(N_USERS))
print(f"peak test MAP@20 {peak:.5f} at f = {f_peak}")
for frac in (0.95, 0.99):
    ok = base[base.test_MAP >= frac * peak]
    if len(ok):
        fmin = int(ok.factors.min())
        SUM[f"f_reaching_{int(frac * 100)}pct"] = fmin
        print(f"  {int(frac * 100)}% of the peak is reached at f = {fmin}")
if 48 in base.factors.values:
    m48 = float(base.loc[base.factors == 48, "test_MAP"].iloc[0])
    SUM["test_MAP_at_48"] = m48
    SUM["headroom_above_48_pct"] = (peak - m48) / m48 * 100
    print(f"  f = 48 (the alpha sweep) reaches {m48:.5f}, "
          f"{(peak - m48) / m48 * 100:+.1f} % from the peak")
print(f"  the manuscript reports {PAPER_MAP} at f = {PAPER_FACTORS}")

# Does the DIVERSITY of plain ALS depend on capacity? That is the real question.
for col in ("artists20", "ILD", "artist_cov"):
    lo, hi = float(base[col].iloc[0]), float(base[col].iloc[-1])
    pct = (hi - lo) / lo * 100 if lo else float("nan")
    SUM[col + "_first_to_last_pct"] = pct
    print(f"  {col:<11} f={int(base.factors.iloc[0]):<4} {lo:7.4f}  ->  "
          f"f={int(base.factors.iloc[-1]):<4} {hi:7.4f}   ({pct:+.1f} %)")

with open(os.path.join(REP, "factor_curve" + tag + ".json"), "w", encoding="utf-8") as fh:
    json.dump(SUM, fh, indent=1, ensure_ascii=False)

# -------------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.1))


def _logx(a, ylab, title):
    a.set(xscale="log", xlabel="n_factors (log scale)", ylabel=ylab, title=title)
    a.set_xticks(GRID)
    a.set_xticklabels([str(g) for g in GRID], fontsize=6, rotation=90)
    a.grid(alpha=.3, which="both")


a = ax[0]
a.plot(base.factors, base.val_MAP, "o-", color="C0", label="validation")
a.plot(base.factors, base.test_MAP, "s--", color="C1", label="test")
a.axhline(PAPER_MAP, color="C3", ls="-.", lw=1.2,
          label=f"manuscript ({PAPER_MAP} at f={PAPER_FACTORS})")
a.axvline(48, color="k", ls=":", lw=1)
a.annotate("48\n(alpha sweep)", (48, float(base.test_MAP.min())), fontsize=7,
           xytext=(4, 2), textcoords="offset points")
_logx(a, "MAP@20", "(a) Accuracy versus capacity")
a.legend(fontsize=7)

a = ax[1]
a.plot(base.factors, base.ILD, "o-", color="C3", label="ILD")
a.tick_params(axis="y", labelcolor="C3")
_logx(a, "ILD", "(b) Diversity of plain ALS")
a2 = a.twinx()
a2.plot(base.factors, base.artists20, "s--", color="C2", label="distinct artists@20")
a2.set_ylabel("distinct artists@20", color="C2")
a2.tick_params(axis="y", labelcolor="C2")
h1, l1 = a.get_legend_handles_labels()
h2, l2 = a2.get_legend_handles_labels()
a.legend(h1 + h2, l1 + l2, fontsize=7, loc="best")

a = ax[2]
a.plot(base.factors, base.artist_cov, "o-", color="C4", label="artist coverage")
a.plot(base.factors, base.cat_cov, "s--", color="C5", label="catalogue coverage")
_logx(a, "coverage", "(c) Aggregate coverage of plain ALS")
a.legend(fontsize=7)

plt.tight_layout()
plt.savefig(os.path.join(REP, "factor_curve" + tag + ".png"), dpi=150)
plt.close()

# Hybrid cost as a function of capacity -- only meaningful with more than one alpha.
if len(ALPHAS) > 1:
    fig, a = plt.subplots(figsize=(7.4, 4.3))
    piv = CV.pivot(index="factors", columns="alpha", values="test_MAP")
    cov = CV.pivot(index="factors", columns="alpha", values="artist_cov")
    a0 = piv.columns[0]
    for col in piv.columns[1:]:
        a.plot(piv.index, (piv[col] - piv[a0]) / piv[a0] * 100, "o-",
               label=f"MAP change, alpha={col:g}")
        a.plot(cov.index, (cov[col] - cov[a0]) / cov[a0] * 100, "s--",
               label=f"artist-coverage change, alpha={col:g}")
    a.axhline(0, color="k", lw=.8)
    _logx(a, "change vs plain ALS (%)", "Does the hybrid trade-off depend on capacity?")
    a.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(REP, "factor_curve_hybrid" + tag + ".png"), dpi=150)
    plt.close()

banner("DONE")
print(f"total {time.time() - t_all:.1f}s -> reports/factor_curve{tag}.{{csv,json,png}}")
