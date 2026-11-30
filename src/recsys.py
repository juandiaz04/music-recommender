"""Recommendation module: ALS for implicit feedback, cluster hybrid and energy quota."""
from __future__ import annotations

import numpy as np
from scipy import sparse


# ------------------------------------------------------------------------ ALS
def bm25_weight(X, K1: float = 100.0, B: float = 0.8):
    """BM25 weighting of the interaction matrix (damps popularity bias)."""
    X = sparse.coo_matrix(X, dtype=np.float64)
    N = X.shape[0]
    idf = np.log(N / (1.0 + np.bincount(X.col, minlength=X.shape[1])))
    row_sums = np.ravel(X.sum(axis=1))
    length_norm = (1.0 - B) + B * row_sums / (row_sums.mean() + 1e-9)
    X.data = X.data * (K1 + 1.0) / (K1 * length_norm[X.row] + X.data) * idf[X.col]
    return X.tocsr()


def _solve_batched(X, Y, Cm, reg, max_elems: int = 40_000_000):
    """One ALS half-step, batching users that share the same interaction count.

    The naive version solves one f x f system per row in a Python loop, which does not
    scale: the full Million Song matrix has 464,573 users, so 20 iterations would mean
    ~18.5 M Python-level solves. Grouping rows by their number of interactions lets
    numpy solve thousands of systems per call.

    The original work did not need this because it used the compiled `implicit`
    library; this is the portable equivalent.
    """
    f = Y.shape[1]
    YtY = Y.T @ Y
    I = np.eye(f)
    out = np.zeros_like(X)
    counts = np.diff(Cm.indptr)
    for n in np.unique(counts):
        rows = np.flatnonzero(counts == n)
        if n == 0:
            continue
        step = max(1, int(max_elems // max(n * f, 1)))
        for s in range(0, len(rows), step):
            blk = rows[s:s + step]
            starts = Cm.indptr[blk]
            gather = starts[:, None] + np.arange(n)[None, :]
            idx = Cm.indices[gather]                       # (B, n)
            cm1 = Cm.data[gather]                          # (B, n)
            Yi = Y[idx]                                    # (B, n, f)
            A = YtY + np.einsum("bnf,bn,bng->bfg", Yi, cm1, Yi) + reg * I
            b = np.einsum("bn,bnf->bf", 1.0 + cm1, Yi)
            # numpy >= 2 reads a 2-D b as a single matrix, so the trailing axis is
            # explicit: (B, f, f) x (B, f, 1) -> (B, f, 1)
            out[blk] = np.linalg.solve(A, b[:, :, None])[:, :, 0]
    return out


def als_fit(R, n_factors: int = 48, reg: float = 1.0, alpha_conf: float = 9.0,
            n_iter: int = 20, seed: int = 0, backend: str = "auto"):
    """Implicit-feedback ALS (Hu, Koren & Volinsky, 2008).

    Factorises R (users x items) as U @ V.T:

        U : one row per USER  -- n_factors numbers summarising their taste
        V : one row per ITEM  -- the same n_factors numbers describing the track

    The predicted affinity of user u for item i is the dot product U[u] . V[i]. The
    factors are not specified in advance; they are discovered by the factorisation.

    For implicit feedback a play count is not a rating, so two quantities are derived:
    preference p_ui (1 if ever played) and confidence c_ui = 1 + alpha_conf * r_ui.
    Unobserved pairs still take part in the optimisation, but with confidence 1.

    NOTE: `alpha_conf` here is the confidence scaling of Hu et al. It is a DIFFERENT
    parameter from the hybrid's `alpha` (see hybrid_scores).

    `backend`:
      "implicit" -- use the compiled library the original work used, if installed.
                    Preferable for a like-for-like comparison, since a hand-written
                    solver is otherwise a confound when numbers differ.
      "numpy"    -- the batched implementation here. No compiler needed.
      "auto"     -- implicit if importable, else numpy.
    """
    if backend in ("auto", "implicit"):
        try:
            from implicit.als import AlternatingLeastSquares
            model = AlternatingLeastSquares(factors=n_factors, regularization=reg,
                                            alpha=alpha_conf, iterations=n_iter,
                                            random_state=seed)
            model.fit(R, show_progress=False)
            return np.asarray(model.user_factors), np.asarray(model.item_factors)
        except ImportError:
            if backend == "implicit":
                raise
    rng = np.random.default_rng(seed)
    m, n = R.shape
    U = rng.normal(0.0, 0.01, (m, n_factors))
    V = rng.normal(0.0, 0.01, (n, n_factors))
    C = R.copy()
    C.data = alpha_conf * C.data              # C holds (c - 1)
    Ct = C.T.tocsr()
    for _ in range(n_iter):
        U = _solve_batched(U, V, C, reg)
        V = _solve_batched(V, U, Ct, reg)
    return U, V


# --------------------------------------------------------------------- hybrid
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


def hybrid_scores(als_scores, cand, profile_u, cluster_of, alpha: float):
    """c'_i = c_i + alpha * p_k(i), with the ALS score min-max scaled first.

    Scaling matters: without it `alpha` means something different for every user,
    because ALS confidences are not on a common scale.

    alpha = 0 recovers plain ALS, so the hybrid is not a separate system but one end
    of a continuum.
    """
    s = als_scores[cand].astype(float)
    rng = s.max() - s.min()
    s = (s - s.min()) / (rng + 1e-9)
    return s + alpha * profile_u[cluster_of[cand]]


# -------------------------------------------------------------- energy quota
ENERGY_EDGES = np.round(np.arange(0.0, 1.0001, 0.1), 2)


def energy_band(energy):
    """Band index for an energy value, with 1.0 folded into the last band."""
    return np.clip(np.digitize(np.asarray(energy, float), ENERGY_EDGES[1:-1]), 0,
                   len(ENERGY_EDGES) - 2)


def build_pool(scores, energy, seen, pool_size: int = 300, min_per_band: int = 5):
    """Offline candidate pool with a guaranteed minimum of tracks per energy band.

    The fuzzy controller asks for ONE target energy at a time, so the output does not
    need to be spread across energies -- the POOL does, otherwise whatever the
    controller asks for may simply not be available and the system silently serves
    the nearest thing instead.

    Filling order: take the top `pool_size` by score, then top up any band below
    `min_per_band` with the best-scoring tracks from that band.

    Returns (pool_idx, info) where info records what the quota cost:
      merit_n / quota_n    how many tracks entered on score versus on quota
      quota_pct_median     preference percentile of the quota-filled tracks
                           (0 = best in catalogue for this user, 100 = worst)
      unfillable           bands where the catalogue itself has too few tracks
    """
    s = scores.astype(float, copy=True)
    s[seen] = -np.inf
    # Only the head of the ranking is ever needed, so a full argsort over the whole
    # catalogue (30 k tracks per user, 460 k users) is wasted work. argpartition
    # gives the top `head` in linear time; only those get sorted.
    head = min(len(s), max(pool_size * 10, 5000))
    cut = np.argpartition(-s, head - 1)[:head]
    cut = cut[np.isfinite(s[cut])]
    order = cut[np.argsort(-s[cut])]

    merit = order[:pool_size]
    chosen = list(merit)
    in_pool = set(chosen)
    bands = energy_band(energy)

    # Preference percentile within the head of the ranking. Tracks beyond `head`
    # are worse than every track considered, so they are reported at 100 %.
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
        pool_size=len(pool_idx),
        merit_n=len(merit),
        quota_n=len(quota),
        merit_pct_median=float(np.median(rank_of[merit])) if len(merit) else np.nan,
        quota_pct_median=float(np.median(rank_of[quota])) if quota else np.nan,
        quota_pct_p90=float(np.percentile(rank_of[quota], 90)) if quota else np.nan,
        unfillable_bands=len(unfillable),
        unfillable_detail=unfillable,
    )
    return pool_idx, info


def pick_for_target_energy(pool_idx, scores, energy, target, played, tol: float = 0.05):
    """Online step: best-scoring unplayed track within `tol` of the target energy.

    Falls back to the nearest available energy and reports it, so the degradation is
    visible instead of silent.
    """
    avail = np.array([i for i in pool_idx if i not in played], dtype=int)
    if len(avail) == 0:
        return None, dict(fallback=True, reason="pool exhausted")
    d = np.abs(energy[avail] - target)
    within = avail[d <= tol]
    if len(within):
        pick = within[np.argmax(scores[within])]
        return int(pick), dict(fallback=False, energy_error=float(abs(energy[pick] - target)))
    pick = avail[int(np.argmin(d))]
    return int(pick), dict(fallback=True, reason="no track within tolerance",
                           energy_error=float(abs(energy[pick] - target)))
