"""End-to-end driver. Writes tables and figures to reports/.

Implements the five changes to the original pipeline:

1. ODE-based HR generator instead of the i.i.d. beta sampler.
2. %HRR zones with a SAMPLED resting-HR distribution instead of a fixed 60 bpm.
3. Candidate pool with a minimum quota per energy band, and the cost of that quota.
4. Three-way split: alpha chosen on validation, reported on test.
5. MAP@20 versus diversity across alpha, on twin axes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from src import perf   # before numpy: the BLAS variables are read when it loads

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import data, physio, recsys, evaluation as ev   # noqa: E402
from src.data import FEATS                        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
REP = os.path.join(HERE, "reports")
os.makedirs(REP, exist_ok=True)

K = 20
POOL = 300
MIN_PER_BAND = 5
ALPHAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]

MSD = os.path.join(DATA, "kaggle")
ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--history", default=os.path.join(DATA, "kaggle", "User Listening History.csv"),
                help="interaction CSV. Use 'Million Song Dataset kaggle/User Listening "
                     "History.csv' for the full 9.7 M-row matrix (not in the repository, "
                     "see README).")
ap.add_argument("--max-users", type=int, default=None, metavar="N",
                help="take a RANDOM sample of N users. The alpha sweep does not need all "
                     "464,573: 20,000 gives the same curve in about a minute, 50,000 in "
                     "under three. Sampling must be random -- taking the first N reproduces "
                     "the ordering bias of the reduced file shipped with the original work.")
ap.add_argument("--min-tracks", type=int, default=6, metavar="N",
                help="keep only users with at least N distinct tracks. The original "
                     "work filters with `count > 5`, i.e. N=6, before training the "
                     "collaborative models. Pass 0 to disable.")
ap.add_argument("--seed", type=int, default=147369)
ap.add_argument("--gpu", default="auto", choices=["auto", "yes", "no"],
                help="'yes' aborts if CUDA is unavailable instead of falling back to "
                     "the CPU silently.")
ap.add_argument("--backend", default="auto", choices=["auto", "implicit", "numpy"],
                help="ALS backend. 'implicit' matches the original work; 'numpy' needs no "
                     "compiled dependency.")
ap.add_argument("--factors", type=int, default=48)
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--tag", default="", metavar="S",
                help="suffix for the output filenames. The report names are otherwise "
                     "fixed, so a quick test run on the reduced file silently "
                     "overwrites the full-dataset report. Use a tag for anything "
                     "that is not the run you intend to cite.")
args = ap.parse_args()
TAG = ("_" + args.tag) if args.tag else ""

USE_GPU, GPU_WHY = perf.resolve_gpu(args.gpu)
RNG = np.random.default_rng(args.seed)
OUT = {"config": {k: str(v) for k, v in vars(args).items()}}


def banner(t):
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


# ----------------------------------------------------------------- 1. physiology
banner("0. BACKEND")
print(perf.describe(gpu=USE_GPU))
print("decision: " + GPU_WHY)

banner("1-2. PHYSIOLOGY: resting-HR distribution and HRR zones")
meta = pd.read_csv(os.path.join(DATA, "fitrec_meta.csv"))
rest_model = physio.RestingHRModel.from_session_meta(meta)
d = rest_model.describe()
print(f"resting-HR model fitted on {d['n_users']} users")
print(f"  resting HR : p10 {d['hr_rest_p10']:.0f} | median {d['hr_rest_median']:.0f} "
      f"| p90 {d['hr_rest_p90']:.0f} bpm")
print(f"  ratio r    : p10 {d['ratio_p10']:.3f} | median {d['ratio_median']:.3f} "
      f"| p90 {d['ratio_p90']:.3f}")
print("  (the %HRmax bias changes sign around r = 0.40-0.43, so this range")
print("   straddles it -- a constant 60 bpm would put the whole cohort on one side)")
OUT["resting_hr_model"] = d

# zone disagreement, with sampled resting HR versus the fixed default
hr_max = meta.dropna(subset=["hr_max_user"]).drop_duplicates("user_id")["hr_max_user"].values
rest_sampled = rest_model.sample(hr_max, RNG)
grid = np.arange(80, 185, 1.0)
rows = []
for hm, hr_s in zip(hr_max, rest_sampled):
    for hr in grid[grid < hm]:
        zm = physio.zone_index(physio.hrmax_fraction(hr, hm), physio.BANDS_HRMAX)
        zs = physio.zone_index(physio.hrr_fraction(hr, hr_s, hm), physio.BANDS_HRR)
        zf = physio.zone_index(physio.hrr_fraction(hr, 60.0, hm), physio.BANDS_HRR)
        rows.append((zm, zs, zf))
Z = np.array(rows)
OUT["zone_disagreement"] = {
    "hrmax_vs_hrr_sampled_pct": float((Z[:, 0] != Z[:, 1]).mean() * 100),
    "hrr_sampled_vs_hrr_fixed60_pct": float((Z[:, 1] != Z[:, 2]).mean() * 100),
}
print(f"\n%HRmax vs %HRR (sampled resting): "
      f"{OUT['zone_disagreement']['hrmax_vs_hrr_sampled_pct']:.1f} % of states differ")
print(f"%HRR sampled vs %HRR with fixed 60: "
      f"{OUT['zone_disagreement']['hrr_sampled_vs_hrr_fixed60_pct']:.1f} % differ "
      f"(this is what the constant was hiding)")

# generator demo
hr_g, x_g, tau_g = physio.generate_hr(55, 185, 145, 60, rng=RNG)
st = physio.series_stats(hr_g)
print(f"\ngenerator demo: tau {tau_g:.0f} s | mean {st['hr_mean']:.1f} (target 145) "
      f"| acf1 {st['acf1']:.2f} | |d60| {st['delta_abs']:.1f}")
OUT["generator_demo"] = {**st, "tau": tau_g}

# ------------------------------------------------------------------- 2. data
banner("3-5. RECOMMENDER: data, split and ALS")
print(f"history file: {os.path.basename(args.history)}")

B = data.prepare(args.history, DATA, min_tracks=args.min_tracks,
                 max_users=args.max_users, seed=args.seed)
OUT["sampling"] = B.info

users, tracks = B.users, B.tracks
R, train = B.R, B.train
ENERGY, ARTIST, Xf, CLUSTER, PROF = (B.energy, B.artist, B.features, B.cluster, B.profile)
VAL_IX, TEST_IX = B.val_ix, B.test_ix

U, V = recsys.als_fit(recsys.bm25_weight(R), n_factors=args.factors, reg=1.0,
                      alpha_conf=9.0, n_iter=args.iters, seed=args.seed,
                      backend=args.backend, use_gpu=USE_GPU)
print(f"ALS: U {U.shape} (one row per user) | V {V.shape} (one row per track)")

# --------------------------------------------------- 3. energy quota and its cost
banner("3-5. SINGLE PASS: pools, quota cost and the alpha sweep")
# One pass over users, in chunks.
#
# The previous version recomputed `U[ui] @ V.T` inside the alpha loop, so the ALS
# scores -- which do not depend on alpha -- were recomputed ten times. It also scored
# one user per BLAS call. At 460 k users that is about four hours, none of it in ALS,
# so a GPU does not help: the cost is in Python loops downstream of the factorisation.
#
# Here the scores are computed once per chunk in a single matrix product, the pool is
# built once, and each alpha only re-ranks the 300-track pool. Metrics are accumulated
# incrementally so nothing of size n_users x n_alphas x K is ever held in memory.
ACC = {a: dict(ap_v=0.0, nd_v=0.0, hit_v=0, n_v=0,
               ap_t=0.0, nd_t=0.0, hit_t=0, n_t=0,
               art=0.0, ild=0.0, eve=0.0, n=0,
               artists=set(), tracks=set()) for a in ALPHAS}
quota_rows = []
CHUNK = 512


def _score_one(rec, held, acc, suffix):
    if held < 0:
        return
    pos = np.where(rec == held)[0]
    acc["n_" + suffix] += 1
    if len(pos):
        r = pos[0] + 1
        acc["ap_" + suffix] += 1.0 / r
        acc["nd_" + suffix] += 1.0 / np.log2(r + 1)
        acc["hit_" + suffix] += 1


for start in range(0, len(users), CHUNK):
    stop = min(start + CHUNK, len(users))
    S = U[start:stop] @ V.T                      # one BLAS call for the whole chunk
    for j, ui in enumerate(range(start, stop)):
        s = S[j]
        pool, info = recsys.build_pool(s, ENERGY, R[ui].indices,
                                       pool_size=POOL, min_per_band=MIN_PER_BAND)
        quota_rows.append(info)
        base = s[pool]
        base = (base - base.min()) / (base.max() - base.min() + 1e-9)
        bonus = PROF[ui][CLUSTER[pool]]
        for a in ALPHAS:
            rec = recsys.top_k_of(pool, base + a * bonus, K)
            acc = ACC[a]
            _score_one(rec, VAL_IX[ui], acc, "v")
            _score_one(rec, TEST_IX[ui], acc, "t")
            dv = ev.list_diversity(rec, ARTIST, Xf)
            acc["art"] += dv["n_artists"]; acc["ild"] += dv["ild"]
            acc["eve"] += dv["evenness"]; acc["n"] += 1
            acc["artists"].update(ARTIST[rec].tolist())
            acc["tracks"].update(rec.tolist())
    if (stop // CHUNK) % 20 == 0 or stop == len(users):
        print(f"  {stop:,}/{len(users):,} users", flush=True)

Q = pd.DataFrame(quota_rows)
OUT["quota"] = dict(
    pool_size_median=float(Q.pool_size.median()),
    quota_n_median=float(Q.quota_n.median()),
    quota_n_mean=float(Q.quota_n.mean()),
    users_needing_quota=int((Q.quota_n > 0).sum()),
    n_users=int(len(Q)),
    merit_pct_median=float(Q.merit_pct_median.median()),
    quota_pct_median=float(Q.quota_pct_median.median()),
    quota_pct_p90=float(Q.quota_pct_p90.median()),
    users_with_unfillable=int((Q.unfillable_bands > 0).sum()),
)
q = OUT["quota"]
print(f"users needing top-up: {q['users_needing_quota']} of {q['n_users']}")
print(f"tracks added by quota: median {q['quota_n_median']:.0f} "
      f"(mean {q['quota_n_mean']:.1f}) on a pool of {q['pool_size_median']:.0f}")
print("\nCOST OF THE QUOTA (preference percentile, 0 = best for this user):")
print(f"  tracks entering on merit : {q['merit_pct_median']:.2f} %")
print(f"  tracks entering on quota : {q['quota_pct_median']:.2f} %  (p90 {q['quota_pct_p90']:.2f} %)")
print(f"users with at least one unfillable band: {q['users_with_unfillable']}")

bands = recsys.energy_band(ENERGY)
cat = pd.Series(bands).value_counts().sort_index()
print("\ncatalogue tracks per energy band:")
for b, n in cat.items():
    lo = recsys.ENERGY_EDGES[b]
    print(f"  [{lo:.1f}, {lo + 0.1:.1f})  {n:6,}")

# ---------------------------------------------- 4-5. alpha sweep, val then test
banner("4-5. ALPHA SWEEP: chosen on validation, reported on test")
n_art, n_trk = B.n_artists_total, len(tracks)
rows = []
for a in ALPHAS:
    acc = ACC[a]
    rows.append(dict(
        alpha=a,
        val_MAP=acc["ap_v"] / max(acc["n_v"], 1),
        val_NDCG=acc["nd_v"] / max(acc["n_v"], 1),
        test_MAP=acc["ap_t"] / max(acc["n_t"], 1),
        test_NDCG=acc["nd_t"] / max(acc["n_t"], 1),
        artists20=acc["art"] / max(acc["n"], 1),
        ILD=acc["ild"] / max(acc["n"], 1),
        evenness=acc["eve"] / max(acc["n"], 1),
        artist_cov=len(acc["artists"]) / n_art,
        cat_cov=len(acc["tracks"]) / n_trk))
SW = pd.DataFrame(rows)
best = SW.loc[SW.val_MAP.idxmax(), "alpha"]
print(SW.round(4).to_string(index=False))
print(f"\nalpha selected on VALIDATION: {best:g}")
print(f"  -> test MAP@20 {SW.loc[SW.alpha == best, 'test_MAP'].iloc[0]:.4f} | "
      f"artists@20 {SW.loc[SW.alpha == best, 'artists20'].iloc[0]:.2f} | "
      f"ILD {SW.loc[SW.alpha == best, 'ILD'].iloc[0]:.3f}")
print(f"  alpha = 0 is plain ALS: test MAP@20 {SW.iloc[0].test_MAP:.4f} | "
      f"artists@20 {SW.iloc[0].artists20:.2f} | ILD {SW.iloc[0].ILD:.3f}")
SW.to_csv(os.path.join(REP, "alpha_sweep" + TAG + ".csv"), index=False)
OUT["alpha_selected_on_validation"] = float(best)

# ------------------------------------------------------------------- figure
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.plot(SW.alpha, SW.test_MAP, "o-", color="C0", label="MAP@20 (test)")
ax.set_xlabel(r"$\alpha$ (weight of the content-based re-ranking)")
ax.set_ylabel("MAP@20", color="C0")
ax.tick_params(axis="y", labelcolor="C0")
ax2 = ax.twinx()
ax2.plot(SW.alpha, SW.artists20, "s--", color="C2", label="distinct artists@20")
ax2.set_ylabel("distinct artists@20", color="C2")
ax2.tick_params(axis="y", labelcolor="C2")
ax.axvline(best, color="k", ls=":", lw=1)
ax.annotate(f"alpha={best:g}\n(chosen on validation)", (best, SW.test_MAP.max()),
            fontsize=8, xytext=(8, -4), textcoords="offset points")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower center")
ax.set_title("Accuracy versus diversity across alpha")
ax.grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(REP, "alpha_map_vs_diversity" + TAG + ".png"), dpi=150)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(SW.alpha, SW.ILD, "o-", color="C3")
ax[0].set(xlabel=r"$\alpha$", ylabel="ILD", title="(a) Sonic diversity")
ax[0].grid(alpha=.3)
ax[1].scatter(Q.quota_n, Q.quota_pct_median, s=8, alpha=.5)
ax[1].axhline(Q.merit_pct_median.median(), color="k", ls="--", lw=1,
              label="median percentile of merit tracks")
ax[1].set(xlabel="tracks added by quota", ylabel="their preference percentile",
          title="(b) Cost of the energy quota")
ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(REP, "quota_and_ild" + TAG + ".png"), dpi=150)
plt.close()

with open(os.path.join(REP, "summary" + TAG + ".json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=1, ensure_ascii=False)

banner("DONE")
print(f"reports written to {REP}")
for f in sorted(os.listdir(REP)):
    print("  ", f)
