"""Shared helpers for the revised pipeline (``System_v2``).

Everything here exists because of a specific problem found while preparing the response
to the reviewers of SMHL-D-26-01119. Each function documents the problem it solves, so
that the reason survives even if the notebook cell that calls it is edited later.

Nothing in this module changes a model or a rule base. It changes how results are
*ordered*, how splits are *produced*, and what is *measured*.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
from scipy import sparse

__all__ = [
    "order_desc", "top_k", "top_k_of",
    "make_split", "split_path",
    "distinct_artists_at_k", "intra_list_diversity", "pielou_evenness",
    "artist_coverage", "catalogue_coverage", "diversity_report",
    "BM25_K1", "BM25_B",
    "ENERGY_EDGES", "energy_band", "cluster_profile", "build_pool", "hybrid_scores",
    "FACTORS", "ALPHA",
]

# --------------------------------------------------------------- chosen operating point
# FACTORS: what the manuscript reports, what the original work's own factor sweep peaks
# at, and -- per the capacity curve -- a point at which MAP@20 is still rising, so there
# is no accuracy argument for going lower. Artist COVERAGE also rises with capacity
# (0.26 at f=48 against 0.54 at f=600), so the diversity argument favours it too.
#
# ALPHA: chosen under a DECLARED accuracy budget of 5 % of MAP, not by maximising
# validation MAP. That distinction matters: MAP decreases monotonically in alpha, so
# selecting the diversity knob by maximising accuracy structurally returns alpha ~ 0.
# That is how the original work arrived at alpha = 0.05, which buys +0.09 % artist
# coverage, -0.15 % distinct artists and -0.66 % ILD -- i.e. nothing measurable.
#
# CAVEAT, stated here because it travels with the number: 0.5 comes from a sweep run at
# f=48 with the library's BM25 defaults. At f=600 the baseline coverage is already more
# than double, so the re-ranking has far less headroom and this value may move. Re-run
# the sweep at f=600 with K1=1.2 before quoting it as final.
FACTORS = 600
ALPHA = 0.5

# ---------------------------------------------------------------------------- BM25
# The original work calls ``bm25_weight(matrix, K1=1.2, B=0.75)`` in notebooks 6, 7, 8
# and 9. Those are NOT the library defaults (implicit defaults to K1=100, B=0.8), and
# the difference is large: K1=1.2 saturates the play count almost to binary, K1=100
# leaves it nearly linear. A comment in notebook 7 wrongly describes 1.2/0.75 as "the
# default values"; the code is right and the comment is wrong. They are named here so
# that no downstream script has to guess.
BM25_K1 = 1.2
BM25_B = 0.75


# ------------------------------------------------------------------- deterministic order
def order_desc(scores, idx):
    """Order ``idx`` by descending ``scores``, breaking ties by ASCENDING index.

    WHY: ties are not hypothetical. A track with no interaction in the training matrix
    gets an item factor solved from ``A x = 0``, i.e. exactly the zero vector, so it
    scores exactly 0.0 for every user. ``np.argpartition`` picks an arbitrary member of
    a tie block, so the same model could return different top-20 lists depending only
    on the code path taken. On a 247-user file that changed 46 % of the lists.

    ``np.lexsort`` takes the LAST key as primary, hence the ordering of the tuple.
    """
    scores = np.asarray(scores)
    idx = np.asarray(idx)
    return idx[np.lexsort((idx, -scores[idx]))]


def top_k(scores, k: int):
    """Indices of the ``k`` highest scores, deterministic in ties.

    Drop-in replacement for the two-line idiom used throughout the original notebooks::

        top_n_index = np.argpartition(s, -k)[-k:]
        top_n_index = top_n_index[np.argsort(s[top_n_index])[::-1]]

    which is correct about the ordering but arbitrary about which tied element it keeps.
    """
    scores = np.asarray(scores).ravel()
    k = int(k)
    if k >= len(scores):
        return order_desc(scores, np.arange(len(scores)))
    part = np.argpartition(-scores, k - 1)[:k]
    thr = scores[part].min()
    strict = np.flatnonzero(scores > thr)
    if len(strict) < k:
        tied = np.flatnonzero(scores == thr)
        sel = np.concatenate([strict, tied[: k - len(strict)]])
    else:
        sel = strict
    return order_desc(scores, sel)[:k]


def top_k_of(idx, vals, k: int):
    """``k`` best of an explicit candidate pool, ties broken by ascending ``idx``."""
    idx = np.asarray(idx)
    vals = np.asarray(vals)
    return idx[np.lexsort((idx, -vals))][:k]


# --------------------------------------------------------------------------- splits
def split_path(name: str, directory: str = "matrices") -> str:
    return os.path.join(directory, f"{name}.pkl")


def make_split(matrix, K: int = 1, seed: int = 123, name: str | None = None,
               directory: str = "matrices", verbose: bool = True):
    """Reproducible ``leave_k_out_split``, persisted to disk.

    WHY: ``implicit.evaluation.leave_k_out_split`` accepts ``random_state`` but only
    uses it inside ``if train_only_size > 0.0:``, and the original work leaves
    ``train_only_size`` at its default of 0.0. The held-out cells are chosen by
    ``_take_tails(..., shuffled=True)``, which shuffles with the GLOBAL numpy RNG and
    never receives ``random_state``. So ``random_state=123`` does not control the split,
    and two calls return different held-out sets.

    Consequences in the original work: no split can be regenerated from the seed, and
    two "separate" splits (validation and test) are independent draws that overlap by a
    few percent rather than being disjoint. Notebooks 6 and 7 work around this by
    saving the matrices to ``matrices/`` and reloading them -- which is the right fix,
    except that ``matrices/`` is not in the repository, so none of the published numbers
    can be reproduced from what was published.

    This function does two things: it seeds the global RNG (the lever that actually
    works), and it writes the split so the exact matrices can be shipped.

    Use ``verify_split_reproducibility.py`` in ``repo_v2`` to re-check the behaviour
    against the installed version of ``implicit``.
    """
    from implicit.evaluation import leave_k_out_split

    if name is not None:
        p_train, p_test = split_path(name + "_train", directory), split_path(name + "_test", directory)
        if os.path.exists(p_train) and os.path.exists(p_test):
            with open(p_train, "rb") as f:
                train = pickle.load(f)
            with open(p_test, "rb") as f:
                test = pickle.load(f)
            if verbose:
                print(f"[v2] split '{name}' reused from {directory}/ "
                      f"({test.nnz} held-out cells)")
            return train, test

    np.random.seed(seed)                       # the lever that actually controls it
    train, test = leave_k_out_split(matrix, K=K, random_state=seed)

    if name is not None:
        os.makedirs(directory, exist_ok=True)
        with open(split_path(name + "_train", directory), "wb") as f:
            pickle.dump(train, f)
        with open(split_path(name + "_test", directory), "wb") as f:
            pickle.dump(test, f)
        if verbose:
            print(f"[v2] split '{name}' created with np.random.seed({seed}) and saved to "
                  f"{directory}/ ({test.nnz} held-out cells)")
    return train, test


def transfer_split(matrix, test_matrix):
    """Apply the held-out cells of ``test_matrix`` to a differently weighted ``matrix``.

    Equivalent to the original ``build_split_from_indices`` but vectorised, so it does
    not build a LIL copy of an 8.3-million-entry matrix one cell at a time.

    WHY it matters: comparing a raw-count model with a BM25-weighted one is only a
    comparison if both are evaluated on the SAME held-out cells. Splitting each matrix
    independently would confound the weighting with the split.
    """
    matrix = sparse.csr_matrix(matrix, copy=True)
    coo = sparse.coo_matrix(test_matrix)
    mask = sparse.csr_matrix((np.ones(coo.nnz, dtype=bool), (coo.row, coo.col)),
                             shape=matrix.shape, dtype=bool)
    held = matrix.multiply(mask).tocsr()
    train = (matrix - held).tocsr()
    train.eliminate_zeros()
    held.eliminate_zeros()
    return train, held


# ---------------------------------------------------------------------- diversity
# WHY these five and not one: the manuscript argues that the hybrid system "introduced
# greater artist diversity" on the strength of a qualitative look at a few lists
# (section 5.5). These are the quantitative versions, and they do not all move in the
# same direction -- which is the point. Per-list diversity and catalogue-level
# diversity are different axes, and model capacity trades one against the other.

def distinct_artists_at_k(rec_artists):
    """Mean number of distinct artists in a top-k list. PER-LIST diversity."""
    return float(np.mean([len(set(a)) for a in rec_artists]))


def intra_list_diversity(features, rec_idx):
    """Mean pairwise Euclidean distance between the audio features of a list (ILD).

    PER-LIST diversity in feature space. Note that a re-ranking which selects tracks
    close to a target energy must LOWER this by construction: it is concentrating the
    list in exactly the space ILD measures.
    """
    feats = np.asarray(features, dtype=float)
    out = []
    for idx in rec_idx:
        X = feats[np.asarray(idx)]
        if len(X) < 2:
            out.append(0.0)
            continue
        d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
        iu = np.triu_indices(len(X), 1)
        out.append(float(d[iu].mean()))
    return float(np.mean(out))


def pielou_evenness(rec_artists):
    """Pielou evenness of the artist distribution within a list, in [0, 1].

    1.0 means every recommended track is by a different artist; low values mean the
    list is dominated by a few. Complements ``distinct_artists_at_k``, which counts
    artists but says nothing about how the 20 slots are shared between them.
    """
    out = []
    for a in rec_artists:
        _, counts = np.unique(np.asarray(a), return_counts=True)
        if len(counts) < 2:
            out.append(0.0)
            continue
        p = counts / counts.sum()
        out.append(float(-(p * np.log(p)).sum() / np.log(len(counts))))
    return float(np.mean(out))


def artist_coverage(rec_artists, n_artists_total: int):
    """Fraction of all artists in the catalogue that appear in ANY list.

    CATALOGUE-level diversity. This is the long-tail metric, and it is the one axis on
    which the energy re-ranking has an advantage that lowering the model's capacity
    cannot reproduce.
    """
    seen = set()
    for a in rec_artists:
        seen.update(np.asarray(a).tolist())
    return len(seen) / float(n_artists_total)


def catalogue_coverage(rec_idx, n_tracks_total: int):
    """Fraction of all tracks that appear in ANY list."""
    seen = set()
    for idx in rec_idx:
        seen.update(np.asarray(idx).tolist())
    return len(seen) / float(n_tracks_total)


def diversity_report(rec_idx, artist_of_track, features=None,
                     n_artists_total=None, n_tracks_total=None) -> dict:
    """All five metrics at once, from a list of top-k index arrays.

    ``artist_of_track`` is an array mapping track index -> artist (any hashable).
    """
    artist_of_track = np.asarray(artist_of_track)
    rec_artists = [artist_of_track[np.asarray(i)] for i in rec_idx]
    rep = {
        "distinct_artists@k": distinct_artists_at_k(rec_artists),
        "evenness": pielou_evenness(rec_artists),
    }
    if features is not None:
        rep["ILD"] = intra_list_diversity(features, rec_idx)
    if n_artists_total:
        rep["artist_coverage"] = artist_coverage(rec_artists, n_artists_total)
    if n_tracks_total:
        rep["catalogue_coverage"] = catalogue_coverage(rec_idx, n_tracks_total)
    return rep


# ------------------------------------------------------------- hybrid re-ranking
# Ported verbatim from `repo_v2/src/recsys.py` so that this directory is self-contained
# and so that ALPHA above means exactly what it meant in the sweep that chose it. Any
# change to these three functions changes what alpha means and invalidates that choice.

ENERGY_EDGES = np.round(np.arange(0.0, 1.0001, 0.1), 2)


def energy_band(energy):
    """Band index for an energy value, with 1.0 folded into the last band."""
    return np.clip(np.digitize(np.asarray(energy, float), ENERGY_EDGES[1:-1]), 0,
                   len(ENERGY_EDGES) - 2)


def cluster_profile(train_df, users, n_clusters: int):
    """Share of each user's listening history falling in each audio-feature cluster."""
    p = (train_df.groupby(["user_id", "cluster"]).size()
         .unstack(fill_value=0).reindex(users).fillna(0.0))
    for c in range(n_clusters):
        if c not in p.columns:
            p[c] = 0.0
    p = p[sorted(p.columns)]
    tot = p.sum(axis=1).replace(0, 1.0)
    return p.div(tot, axis=0).values


def build_pool(scores, energy, seen, pool_size: int = 300, min_per_band: int = 5):
    """Candidate pool with a guaranteed minimum of tracks per energy band.

    WHY a quota: the fuzzy controller asks for ONE target energy at a time, so the
    OUTPUT need not span the energy axis but the POOL must. The catalogue is heavily
    skewed towards high energy (26 % of tracks above 0.9, 2 % below 0.1) while the
    controller's `Low` consequent defuzzifies to 0.044 -- exactly where there is least
    to choose from. Without the quota a low-energy request silently gets served the
    nearest thing available, which can be far away.

    Returns (pool_idx, info); `info` records what the quota cost in preference terms.
    """
    s = scores.astype(float, copy=True)
    s[seen] = -np.inf
    head = min(len(s), max(pool_size * 10, 5000))
    cut = np.argpartition(-s, head - 1)[:head]
    cut = cut[np.isfinite(s[cut])]
    order = order_desc(s, cut)                     # ties by ascending index

    merit = order[:pool_size]
    chosen = list(merit)
    in_pool = set(chosen)
    bands = energy_band(energy)

    n_total = int(np.isfinite(s).sum())
    rank_of = np.full(len(s), 100.0)
    rank_of[order] = np.arange(len(order)) / max(n_total - 1, 1) * 100.0

    quota, unfillable = [], []
    for b in range(len(ENERGY_EDGES) - 1):
        have = int((bands[merit] == b).sum())
        if have >= min_per_band:
            continue
        pool_b = order[(bands[order] == b)]
        need = min_per_band - have
        extra = [i for i in pool_b if i not in in_pool][:need]
        if len(extra) < need:
            unfillable.append(dict(band=b, available=int(len(pool_b)), needed=need,
                                   added=len(extra)))
        chosen.extend(extra)
        in_pool.update(extra)
        quota.extend(extra)

    pool_idx = np.array(chosen, dtype=int)
    info = dict(
        pool_size=len(pool_idx), merit_n=len(merit), quota_n=len(quota),
        merit_pct_median=float(np.median(rank_of[merit])) if len(merit) else float("nan"),
        quota_pct_median=float(np.median(rank_of[quota])) if quota else float("nan"),
        unfillable_bands=len(unfillable), unfillable_detail=unfillable,
    )
    return pool_idx, info


def hybrid_scores(als_scores, cand, profile_u, cluster_of, alpha: float):
    """`c'_i = c_i + alpha * p_k(i)`, with the ALS score min-max scaled first.

    The scaling is not cosmetic: without it `alpha` means something different for every
    user, because ALS confidences are not on a common scale. `alpha = 0` recovers plain
    ALS, so the hybrid is one end of a continuum rather than a separate system.
    """
    s = als_scores[cand].astype(float)
    rng = s.max() - s.min()
    s = (s - s.min()) / (rng + 1e-9)
    return s + alpha * profile_u[cluster_of[cand]]

# --- donde estan las trazas de FitRec ------------------------------------------
# Los cuadernos 1, 2, 2b y 10 tenian cada uno su propia linea
#     DIR_FC = os.path.join('..', '..', 'fc_mejoras', 'data')
# una ruta relativa a una carpeta FUERA del repositorio, asi que solo resolvia en la
# maquina donde se escribieron. En cualquier otra copia los cuatro morian en su primera
# celda de lectura. Aqui hay una sola definicion y los cuatro la llaman.
FITREC_FILES = ("fitrec_meta.csv", "fitrec_traces_10s.csv.gz", "pipeline_ajustes.csv")


def fitrec_candidates():
    """Los sitios donde se busca, en orden de preferencia."""
    return [os.environ.get("FITREC_DIR"),
            os.path.join("data", "fitrec"),
            os.path.join("..", "..", "fc_mejoras", "data"),
            os.path.join("..", "fc_mejoras", "data"),
            os.path.join("..", "..", "..", "fc_mejoras", "data")]


def fitrec_dir(required=FITREC_FILES, verbose=True):
    """La primera carpeta candidata que contenga TODOS los ficheros pedidos.

    Falla con un mensaje que dice que copiar, donde ponerlo y donde se ha buscado, en
    lugar de un FileNotFoundError a mitad de un stack de pandas.
    """
    cand = fitrec_candidates()
    for d in cand:
        if d and all(os.path.exists(os.path.join(d, f)) for f in required):
            if verbose:
                print(f"trazas de FitRec en: {d}")
            return d
    aviso = ["No se encuentran los datos de FitRec. Hacen falta estos ficheros:"]
    aviso += [f"    {f}" for f in required]
    aviso += ["Unos 15 MB en total; los produce",
              "fc_mejoras/validacion_modulo_fisiologico.ipynb.",
              "Ponlos en System_v2/data/fitrec/, o exporta FITREC_DIR a su carpeta.",
              "Buscado en: " + ", ".join(repr(d) for d in cand if d)]
    raise FileNotFoundError(os.linesep.join(aviso))
