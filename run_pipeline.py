"""End-to-end driver. Writes tables and figures to reports/.

Implements the five changes to the original pipeline:

1. ODE-based HR generator instead of the i.i.d. beta sampler.
2. %HRR zones with a SAMPLED resting-HR distribution instead of a fixed 60 bpm.
3. Candidate pool with a minimum quota per energy band, and the cost of that quota.
4. Three-way split: alpha chosen on validation, reported on test.
5. MAP@20 versus diversity across alpha, on twin axes.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import physio, recsys, evaluation as ev   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
REP = os.path.join(HERE, "reports")
os.makedirs(REP, exist_ok=True)

K = 20
POOL = 300
MIN_PER_BAND = 5
ALPHAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
FEATS = ["danceability", "energy", "acousticness", "instrumentalness",
         "liveness", "valence", "speechiness"]
RNG = np.random.default_rng(147369)
OUT = {}


def banner(t):
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


# ----------------------------------------------------------------- 1. physiology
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
MSD = os.path.join(DATA, "Million Song Dataset kaggle")
hist = pd.read_csv(os.path.join(DATA, "User Listening History_reduced.csv"))
music = pd.read_csv(os.path.join(MSD, "Music Info.csv")).drop_duplicates("track_id")
clus = pd.read_csv(os.path.join(DATA, "track_clusters.csv"))
clus.columns = ["track_id", "cluster"]
hist = hist.merge(music[["track_id", "artist", "energy"]], on="track_id", how="left")
hist = hist.merge(clus, on="track_id", how="left")

train, val, test = ev.three_way_split(hist)
users = np.sort(hist.user_id.unique())
tracks = np.sort(hist.track_id.unique())
uix = {u: i for i, u in enumerate(users)}
tix = {t: i for i, t in enumerate(tracks)}
print(f"interactions {len(hist):,} | users {len(users)} | tracks {len(tracks):,}")
print(f"train {len(train):,} | validation {len(val)} users | test {len(test)} users")

R = sparse.csr_matrix((train.playcount.astype(float),
                       (train.user_id.map(uix), train.track_id.map(tix))),
                      shape=(len(users), len(tracks)))
U, V = recsys.als_fit(recsys.bm25_weight(R), n_factors=48, reg=1.0,
                      alpha_conf=9.0, n_iter=20, seed=1)
print(f"ALS: U {U.shape} (one row per user) | V {V.shape} (one row per track)")

mi = music.set_index("track_id")
ENERGY = mi.loc[tracks, "energy"].astype(float).values
ARTIST = mi.loc[tracks, "artist"].values
Xf = mi.loc[tracks, FEATS].astype(float).values
Xf = (Xf - Xf.mean(0)) / (Xf.std(0) + 1e-9)
CLUSTER = clus.set_index("track_id").loc[tracks, "cluster"].astype(int).values
PROF = recsys.cluster_profile(train, users, int(clus.cluster.max()) + 1)
VAL_IX = np.array([tix.get(val.get(u), -1) for u in users])
TEST_IX = np.array([tix.get(test.get(u), -1) for u in users])

# --------------------------------------------------- 3. energy quota and its cost
banner("3. ENERGY QUOTA: minimum 5 tracks per 0.1 band")
quota_rows = []
POOLS = {}
for ui in range(len(users)):
    s = U[ui] @ V.T
    pool, info = recsys.build_pool(s, ENERGY, R[ui].indices,
                                   pool_size=POOL, min_per_band=MIN_PER_BAND)
    POOLS[ui] = pool
    quota_rows.append(info)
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


def recommend_all(alpha):
    out = []
    for ui in range(len(users)):
        s = U[ui] @ V.T
        pool = POOLS[ui]
        sc = recsys.hybrid_scores(s, pool, PROF[ui], CLUSTER, alpha)
        out.append(pool[np.argsort(-sc)[:K]])
    return out


n_art, n_trk = music.artist.nunique(), len(tracks)
rows = []
LISTS = {}
for a in ALPHAS:
    rec = recommend_all(a)
    LISTS[a] = rec
    v = ev.summarise(rec, VAL_IX, ARTIST, Xf, n_art, n_trk, K)
    t = ev.summarise(rec, TEST_IX, ARTIST, Xf, n_art, n_trk, K)
    rows.append(dict(alpha=a, val_MAP=v["MAP"], val_NDCG=v["NDCG"],
                     test_MAP=t["MAP"], test_NDCG=t["NDCG"],
                     artists20=t["artists20"], ILD=t["ILD"], evenness=t["evenness"],
                     artist_cov=t["artist_coverage"], cat_cov=t["catalogue_coverage"]))
SW = pd.DataFrame(rows)
best = SW.loc[SW.val_MAP.idxmax(), "alpha"]
print(SW.round(4).to_string(index=False))
print(f"\nalpha selected on VALIDATION: {best:g}")
print(f"  -> test MAP@20 {SW.loc[SW.alpha == best, 'test_MAP'].iloc[0]:.4f} | "
      f"artists@20 {SW.loc[SW.alpha == best, 'artists20'].iloc[0]:.2f} | "
      f"ILD {SW.loc[SW.alpha == best, 'ILD'].iloc[0]:.3f}")
print(f"  alpha = 0 is plain ALS: test MAP@20 {SW.iloc[0].test_MAP:.4f} | "
      f"artists@20 {SW.iloc[0].artists20:.2f} | ILD {SW.iloc[0].ILD:.3f}")
SW.to_csv(os.path.join(REP, "alpha_sweep.csv"), index=False)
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
plt.savefig(os.path.join(REP, "alpha_map_vs_diversity.png"), dpi=150)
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
plt.savefig(os.path.join(REP, "quota_and_ild.png"), dpi=150)
plt.close()

with open(os.path.join(REP, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=1, ensure_ascii=False)

banner("DONE")
print(f"reports written to {REP}")
for f in sorted(os.listdir(REP)):
    print("  ", f)
