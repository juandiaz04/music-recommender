"""Shared data loading, filtering and splitting.

Extracted so that `run_pipeline.py` and `run_factor_curve.py` cannot drift apart. The
factor curve is only meaningful as an answer to "does the alpha conclusion depend on
model capacity?" if both scripts train on byte-identical data and evaluate against the
same held-out interactions. Two copies of this code would eventually stop agreeing.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from . import evaluation as ev, recsys

FEATS = ["danceability", "energy", "acousticness", "instrumentalness",
         "liveness", "valence", "speechiness"]


@dataclass
class Bundle:
    """Everything downstream of loading, with nothing model-specific in it."""
    R: sparse.csr_matrix
    users: np.ndarray
    tracks: np.ndarray
    train: pd.DataFrame
    energy: np.ndarray
    artist: np.ndarray
    features: np.ndarray
    cluster: np.ndarray
    profile: np.ndarray
    val_ix: np.ndarray
    test_ix: np.ndarray
    n_artists_total: int
    info: dict = field(default_factory=dict)


def prepare(history: str, data_dir: str, min_tracks: int = 6,
            max_users: int | None = None, seed: int = 147369,
            verbose: bool = True) -> Bundle:
    """Load, filter, sample, split and index. Deterministic given `seed`.

    The sampling RNG is derived from `seed` alone and is NOT the caller's generator.
    In the original single-script version the sample was drawn from an RNG that the
    physiology section had already consumed, so the set of users depended on how many
    draws happened earlier in the file. Any change upstream silently reshuffled the
    cohort, which would make the factor curve incomparable to the alpha sweep.
    """
    msd = os.path.join(data_dir, "kaggle")
    log = print if verbose else (lambda *a, **k: None)

    hist = pd.read_csv(history)
    music = pd.read_csv(os.path.join(msd, "Music Info.csv")).drop_duplicates("track_id")
    clus = pd.read_csv(os.path.join(data_dir, "track_clusters.csv"))
    clus.columns = ["track_id", "cluster"]

    n_raw = hist.user_id.nunique()
    if min_tracks and min_tracks > 1:
        # Same filter as the original work: `value_counts() > 5` on user_id, which
        # counts ROWS, and each row is one (user, track) pair -- so distinct tracks.
        #
        # NOTE: the original notebook's prose says "at least 10 songs" while its code
        # says `> 5`. The code is what produced the published numbers.
        counts = hist.user_id.value_counts()
        hist = hist[hist.user_id.isin(counts[counts >= min_tracks].index)].copy()
        log(f"filter >= {min_tracks} distinct tracks: "
            f"{hist.user_id.nunique():,} of {n_raw:,} users kept")

    n_all = hist.user_id.nunique()
    sampled = bool(max_users and max_users < n_all)
    if sampled:
        # RANDOM sample, not the first N: the reduced file shipped with the original
        # work is the first 250 users of the raw file, so its composition depends on
        # whatever order the export happened to be in.
        rng = np.random.default_rng(seed)
        keep = rng.choice(np.sort(hist.user_id.unique()), size=max_users, replace=False)
        hist = hist[hist.user_id.isin(keep)].copy()
        log(f"random sample: {max_users:,} of {n_all:,} users ({len(hist):,} interactions)")

    hist = hist.merge(music[["track_id", "artist", "energy"]], on="track_id", how="left")
    hist = hist.merge(clus, on="track_id", how="left")
    hist = hist.dropna(subset=["artist", "energy", "cluster"])

    train, val, test = ev.three_way_split(hist, seed=seed)
    users = np.sort(hist.user_id.unique())
    tracks = np.sort(hist.track_id.unique())
    uix = {u: i for i, u in enumerate(users)}
    tix = {t: i for i, t in enumerate(tracks)}
    log(f"interactions {len(hist):,} | users {len(users):,} | tracks {len(tracks):,}")
    log(f"train {len(train):,} | validation {len(val):,} users | test {len(test):,} users")

    R = sparse.csr_matrix((train.playcount.astype(float),
                           (train.user_id.map(uix), train.track_id.map(tix))),
                          shape=(len(users), len(tracks)))

    mi = music.set_index("track_id")
    Xf = mi.loc[tracks, FEATS].astype(float).values
    Xf = (Xf - Xf.mean(0)) / (Xf.std(0) + 1e-9)

    return Bundle(
        R=R, users=users, tracks=tracks, train=train,
        energy=mi.loc[tracks, "energy"].astype(float).values,
        artist=mi.loc[tracks, "artist"].values,
        features=Xf,
        cluster=clus.set_index("track_id").loc[tracks, "cluster"].astype(int).values,
        profile=recsys.cluster_profile(train, users, int(clus.cluster.max()) + 1),
        val_ix=np.array([tix.get(val.get(u), -1) for u in users]),
        test_ix=np.array([tix.get(test.get(u), -1) for u in users]),
        n_artists_total=int(music.artist.nunique()),
        info=dict(users_raw=int(n_raw), min_tracks=int(min_tracks),
                  users_available=int(n_all), users_used=int(len(users)),
                  n_tracks=int(len(tracks)), n_interactions=int(len(hist)),
                  random_sample=sampled),
    )
