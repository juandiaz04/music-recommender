"""Splits, ranking accuracy and diversity metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


# ------------------------------------------------------------------- splits
def three_way_split(hist: pd.DataFrame, seed: int = 7):
    """Hold out two interactions per user: one for validation, one for test.

    Reviewer 1 asked explicitly whether a separate validation set was used before
    reporting final test results. It is needed here because alpha is chosen by
    sweeping: picking it on the test set would be optimising on the evaluation data.

    Users with fewer than 4 interactions are kept in training only -- there is not
    enough signal to hold anything out.
    """
    rng = np.random.default_rng(seed)
    val, test = {}, {}
    for u, g in hist.groupby("user_id"):
        if len(g) < 4:
            continue
        pick = rng.choice(g.index.values, size=2, replace=False)
        val[u] = hist.loc[pick[0], "track_id"]
        test[u] = hist.loc[pick[1], "track_id"]
    held = set(val.values()) | set(test.values())
    mask = ~hist.apply(lambda r: (r.user_id in val and r.track_id in
                                  (val[r.user_id], test[r.user_id])), axis=1)
    return hist[mask].copy(), val, test


# ---------------------------------------------------------------- accuracy
def ranking_metrics(rec_lists, held_idx, k: int = 20):
    """Leave-one-out MAP@k, NDCG@k and hit rate."""
    ap, ndcg, hits = [], [], 0
    for u, rec in enumerate(rec_lists):
        if held_idx[u] < 0:
            continue
        pos = np.where(np.asarray(rec[:k]) == held_idx[u])[0]
        if len(pos):
            r = pos[0] + 1
            ap.append(1.0 / r)
            ndcg.append(1.0 / np.log2(r + 1))
            hits += 1
        else:
            ap.append(0.0)
            ndcg.append(0.0)
    n = max(len(ap), 1)
    return dict(MAP=float(np.mean(ap)), NDCG=float(np.mean(ndcg)),
                hit_rate=hits / n, n_users=len(ap))


# --------------------------------------------------------------- diversity
def intra_list_diversity(idx, features):
    """Mean pairwise euclidean distance in the standardised audio-feature space."""
    Z = features[np.asarray(idx, dtype=int)]
    if len(Z) < 2:
        return 0.0
    d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(len(Z), 1)
    return float(d[iu].mean())


def pielou_evenness(labels):
    """Normalised entropy, H / log S. Raw entropy over 20 items is badly biased."""
    _, c = np.unique(labels, return_counts=True)
    if len(c) < 2:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(c)))


def list_diversity(idx, artists, features):
    a = artists[np.asarray(idx, dtype=int)]
    return dict(n_artists=len(set(a)),
                ild=intra_list_diversity(idx, features),
                evenness=pielou_evenness(a))


def coverage(rec_lists, artists, n_artists_total, n_tracks_total):
    """Aggregate: is the system serving everybody the same names?"""
    allrec = np.concatenate([np.asarray(r, dtype=int) for r in rec_lists])
    return dict(artist_coverage=len(set(artists[allrec])) / n_artists_total,
                catalogue_coverage=len(set(allrec.tolist())) / n_tracks_total)


def summarise(rec_lists, held_idx, artists, features, n_artists_total,
              n_tracks_total, k: int = 20):
    acc = ranking_metrics(rec_lists, held_idx, k)
    per = pd.DataFrame([list_diversity(r[:k], artists, features) for r in rec_lists])
    cov = coverage([r[:k] for r in rec_lists], artists, n_artists_total, n_tracks_total)
    return {**acc,
            "artists20": float(per.n_artists.mean()),
            "ILD": float(per.ild.mean()),
            "evenness": float(per.evenness.mean()),
            **cov}
