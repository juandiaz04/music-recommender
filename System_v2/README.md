# System_v2 — revised pipeline for the response to reviewers (SMHL-D-26-01119)

This is the nine-notebook pipeline of `../System/` with the changes made while preparing
the response to the reviewers. `../System/` and `../System_EDO/` are **left untouched**.

Notebooks 1, 2 and 2b are rewrites, carried over from `../System_EDO/` and already
executed. Notebooks 3 to 9 are the originals with changes patched in and marked. Every
patched cell has had its stored output cleared, so **an empty output means "not re-run
yet", not "produced nothing"**.

```
System_v2/
├── 1.Data Generator (EDO).ipynb            rewritten, EXECUTED
├── 2.Energy Calculator (HRR).ipynb         rewritten, EXECUTED
├── 2b.Intensity control experiment.ipynb   new, EXECUTED
├── 3. Content based filtering.ipynb        original + patches
├── 4. Item-based collaborative filtering.ipynb
├── 5. User-based collaborative filtering.ipynb
├── 6. ALS collaborative filtering.ipynb
├── 7. Collaborative models comparations.ipynb
├── 8. Hybrid system.ipynb
├── 9. Final system.ipynb                   original + the largest set of patches
├── 10. Real trace recommendations.ipynb    new, NOT executed (needs the ALS fit)
├── v2_helpers.py                           shared helpers, imported as `v2`
├── v2_controller.py                        the %HRR controller as a module
├── setup_data.py                           populates data/ and reports what is missing
├── stratified_retrieval.py                 carried over from System_EDO
└── outputs/                                written by notebook 10 (git-ignored)
```

## Getting it to run

```powershell
py -3 setup_data.py
```

It hard-links what exists from `../System/data` and `../System_EDO/data`, and names what
is missing. Execution order is `1 → 2 → 2b → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10`.

**Two interpreters are needed.** `implicit` has no Windows wheel for Python 3.15, and the
environment these notebooks were run in has `scikit-fuzzy` on 3.15 and `implicit` on 3.12.
Notebooks 1, 2 and 2b need `scikit-fuzzy`; 4 to 9 need `implicit`; **notebook 10 needs
both**, so install `scikit-fuzzy` (and `networkx`) into the 3.12 environment and run it there.

**One required input is not in the repository**: `data/User Listening History_modified.csv`,
the 8,332,242 interactions over 464,573 users that notebooks 4 to 9 all read. Neither it
nor the raw `User Listening History.csv` it derives from is tracked. So are `matrices/`
(the persisted splits) and `models/` (the fitted ALS models). `v2_helpers.make_split`
removes the dependency on `matrices/` by regenerating a seeded split when absent; the
interaction file and the fitted models still have to be supplied.

## Running this on another machine

Three things do not travel with the repository, and all three have to be put in place by
hand. The notebooks will otherwise either fall back to a reduced dataset without saying
much about it, or fail outright.

**1. Interpreter.** `implicit` has no Windows wheel for Python 3.15. Notebooks 1, 2 and 2b
need `scikit-fuzzy`; 4 to 9 need `implicit`; **notebook 10 needs both**:

```
pip install implicit==0.7.3 scikit-fuzzy networkx nbformat nbconvert ipykernel             pandas numpy scipy scikit-learn matplotlib tqdm
```

**2. Data inside `System_v2/data/`** (git-ignored; `setup_data.py` links what it finds in
`../System/data` and `../System_EDO/data`):

| file | size | needed by |
|---|---|---|
| `Million Song Dataset kaggle/Music Info.csv` | 15 MB | 3 to 10 |
| `track_clusters.csv` | 2 MB | 8, 9, 10 |
| `User Listening History_modified.csv` | 501 MB | 4 to 10 |
| `spotify_songs.csv`, `exercise_*.csv` | 8 MB | 1, 2, 2b |

`User Listening History_modified.csv` is derived by notebook 1 from the raw
`User Listening History.csv` (602 MB), which is not in the repository either. Copy one or
the other. **Without it the notebooks fall back to `User Listening History_reduced.csv`
(299 KB), and the model that comes out is not the model of the paper** — the notebooks say
so when it happens, but it is easy to miss.

**3. Paths that reach outside the repository.** Notebook 10 reads the FitRec traces from
`../../fc_mejoras/data/`, a sibling of the repository rather than a folder inside it:

| file | size |
|---|---|
| `fitrec_traces_10s.csv.gz` | 13 MB |
| `fitrec_meta.csv` | 1 MB |
| `pipeline_ajustes.csv` | 1 MB |

So the layout has to be reproduced, `<root>/TFM-Music-Recommendation-System/` next to
`<root>/fc_mejoras/data/`, or `DIR_FC` in notebook 10 cell 2 repointed.

**Notebook 10 also fits ALS at 600 factors**, about 14 minutes on one thread over the full
464,573-user matrix. It caches `U` (1.1 GB) and `V` (72 MB) as `.npy` under `outputs/` and
opens `U` with mmap, so a second run is immediate. The cache key is the operating point and
the matrix shape, not the chosen subjects, so changing the selection does not force a refit.

Execution order: `1 -> 2 -> 2b -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 9 -> 10`. `build_nb10.py`
regenerates notebook 10 from source if its cells need changing.

## What changed, and why

### Physiology — notebooks 1, 2, 2b, 9

| change | why |
|---|---|
| Beta sampling → first-order ODE `τ·dHR/dt = K·u − HR` | The beta generator has no temporal structure at all: acf1 ≈ −0.01 against 0.64 in real data, and it jumps twice as far minute to minute (delta_abs 12.83 vs 6.43). The ODE gives acf1 0.83 and delta_abs 6.72. |
| Gym Members dataset → FitRec | 4,324 real sessions, with HR_max taken from each user's own history (136 distinct values, range 155–215) instead of an age formula. τ identified per session by ARX. |
| %HRmax → %HRR, ACSM cut points rebuilt | The ACSM zones are defined on the reserve. The cuts are 30/40/60/90 % in %HRR against 57/64/77/96 % in %HRmax, so the membership functions had to be rebuilt entirely — porting the input without moving the cuts would break the controller. |
| `hr_max = 208 − 0.7·age` removed | Measured HR_max and HR_rest replace it. |
| 1-minute delta → 3-minute least-squares slope | Variance drops from `2σ²` to `0.1σ²`, and with τ ≈ 135 s three minutes is about 1.3 time constants. |
| Variation boundaries from real percentiles | `A = 0.0230`, `B = 0.0664` reserve/min, the 60th and 90th percentiles of the absolute slope over 304,237 real FitRec minutes. The originals had no stated origin. |
| Controller output clipped to [0, 1] | Outside that range it is not a valid Spotify `energy` value. |
| **Heart-rate series sorted by minute** (notebook 9) | The original extracted the series without ordering it, so the slope was computed over whatever row order the CSV happened to have. This is a bug, not a style change. |
| `FuzzyController` / `EnergyCalculator` de-duplicated | They were defined twice, in notebook 2 and again in notebook 9. Notebook 9 now carries the %HRR versions. |

**The rule base is unchanged throughout.** What changed is how its two inputs are defined
and scaled.

Two things this does **not** fix, both stated in the notebooks:

- **HR_rest is 60 bpm for every user in FitRec** — one distinct value across 4,327 rows.
  It is a dataset default, not a measurement, so the reserve is individualised only
  through HR_max. %HRR is still preferable to %HRmax because the offset is real, but it
  must not be described as a measured per-subject reserve.
- **The implicit set point is unchanged.** The neutral band still spans *Moderate* to
  *Vigorous*, ~40–90 %HRR, so a deliberately easy session still receives high-energy
  music. Conditioning the policy on the session's purpose changes the rules, not their
  calibration — which is what notebook 2b measures.

### Notebook 2b — the intensity-control experiment

New. It answers the circularity objection without claiming that music moves heart rate.
Two controllers over 28,080 simulated minutes (80 individuals × 5 protocols):

- **A**, the current design: absolute %HRR zone + slope. It has no notion of what the
  session is for.
- **B**, error-based: antecedent 1 becomes `e = x_target − x`, where `x_target` is the
  steady-state %HRR that the prescribed intensity implies.

**The loop is open.** `x` is simulated from the prescribed intensity alone; the requested
energy is computed *from* `x` and never fed back. Nothing here assumes the music has any
authority over heart rate — consistent with Terry et al. (2020), where the pooled effect
on heart rate is g = 0.07, not significant. What is measured is whether the policy's
*request* is coherent with what the session *prescribes*.

Results as executed:

| | A (current) | B (error) |
|---|---|---|
| Spearman ρ(error, requested energy) | **+0.098** | **+0.949** |
| Zone 3 minutes asking for *low* energy | **29.7 %** | 2.2 % |
| Zone 1 minutes asking for *high* energy | 2.4 % | 20.4 % |

Read it this way: **the headline is the 29.7 % and the ρ of +0.098.** With this plant map
an easy run lands at ~0.633 %HRR, which is *Vigorous* on the ACSM scale, and a VO2
interval at ~0.878, which is *Near Maximal*. A's rules then say `Vigorous & Zero → Medium`
and `Near Maximal → Low`, so the current design asks for calm music during the hard
intervals and mid-energy music during the easy runs. The sign is roughly inverted with
respect to the session's purpose. **The ACSM bands are not training zones**, and an
antecedent built on them cannot express session purpose. That argument depends on no
tunable parameter, and the sensitivity analysis in §6.3 is flat across the whole swept
range of %HRR-at-threshold.

Two honest qualifications:

- **A wins the zone-1 column by accident**, not by design: the plant map compresses
  everything upward and puts easy runs in the *Vigorous* band, where the rule happens to
  say `Medium`. It does not know the session is easy.
- **B's 20.4 % is a real defect in B.** It is not the transport lag: only 6.8 % of zone-1
  minutes have an error above `2·DEAD_BAND`. It is the membership geometry — `er['P']` is
  a trapezoid starting at **zero**, so an error of 0.03 already gives 0.6 membership in
  *Positive*, and at `err = D` both *Zero* and *Positive* evaluate to 1.0. Once the slope
  decays below `B_SLOPE` the derivative term stops protecting and the rule fires `High`
  with the heart rate essentially on target. Measuring the error against the ODE's
  predicted transient instead of its steady state cuts minute 0 from 100 % to 11 % and the
  overall figure to 12.5 %; the residual is measurement noise through a dead band narrower
  than 2σ (`D = 0.05`, `σ = 0.027`). **Not yet applied** — the fix is `D ≥ 3σ` and
  `er['P']` starting at `D`.

### Recommender — notebooks 3 to 8

| change | why |
|---|---|
| `np.argpartition` → `v2.top_k` everywhere | A track with no training interaction gets an item factor solved from `A x = 0`, i.e. exactly the zero vector, so it scores exactly 0.0 for every user. `argpartition` picks an arbitrary member of a tie block. On a 247-user file, 46 % of lists changed depending only on the code path. `v2.top_k` breaks ties by ascending track index. |
| `leave_k_out_split` → `v2.make_split` | `leave_k_out_split` accepts `random_state` but only uses it inside `if train_only_size > 0.0:`, and this work leaves `train_only_size` at 0.0. The held-out cells come from `_take_tails(..., shuffled=True)`, which shuffles with the **global** numpy RNG and never receives `random_state`. `v2.make_split` seeds the global RNG — the lever that actually works — and persists the split. |
| BM25 parameters named explicitly | See below. This is the single most consequential preprocessing choice in the pipeline. |
| Diversity measured, not asserted | Five metrics: distinct artists\@20, ILD, Pielou evenness, artist coverage, catalogue coverage. Section 5.5 argued for "greater artist diversity" from a qualitative look at a few lists. |
| Joint (factors × alpha) grid added | See below. |
| Capacity curve added, from 2 factors | The original grid starts at 200, so it cannot show the shape at low capacity. |
| Alpha sweep for the hybrid added | One operating point cannot show whether the accuracy/diversity trade is worth making. |
| Physiology-only baseline added | Separates the recommender's contribution from plain energy matching. |
| 40,000-user evaluation subset made explicit | It is a subsample of the 464,573 available users, and the manuscript does not say so. |

The additions in notebooks 6, 7 and 8 are **left unexecuted**: the original grid searches
took over four hours each, and a single ALS fit at 600 factors takes 14 minutes.

### Notebook 10 — real traces and the recommendations they produce

New. It is the direct answer to Reviewer 1's first comment: it takes **real** FitRec
heart-rate recordings, runs the %HRR controller over them minute by minute, and records
the track the full hybrid recommender actually serves at each song slot.

Design decisions worth stating, because each is a thing a reviewer can object to:

* **The sessions are stratified**, by sport and by tercile of mean intensity, not drawn at
  random. Twelve random draws from 6,232 sessions would almost all be indoor cycling of
  similar length, and the demonstration would show nothing about the range.
* **One sample per minute, unsmoothed.** The controller's slope window is three minutes
  and song slots are of that order, so the 10-second grid is decimated rather than
  filtered. The measurement noise is part of what the controller has to handle; removing
  it here would flatter the result.
* **The subjects are composites, and the pairing is arbitrary.** No person in these data
  contributes both a heart-rate recording and a listening history, so each subject pairs a
  real FitRec session with a real Million Song Dataset history, by position over users
  sorted by id. Reproducible, and meaningless. The exported JSON records this per subject.
* **The loop is open.** The trace is a historical recording; the system reads it and does
  not alter it. No effect of music on heart rate is assumed, which is the honest position
  given that the meta-analytic estimate is small and not significant (g = 0.07, 95 % CI
  [-0.03, 0.16]; Terry et al., 2020).
* **`margen` is the diagnostic that matters**: how far the served track's energy was from
  the requested energy. If it is routinely large, the energy-quota pool is not covering the
  energy axis and the system is quietly serving whatever is nearest.

Operating point: `f = 600`, re-ranking `alpha = 0.5`, ALS confidence `alpha = 9`,
`reg = 1`, BM25 `K1 = 1.2 / B = 0.75`. The first two come from `v2_helpers`, where the
reasoning and the caveat on `alpha` are documented; **`alpha = 0.5` was chosen from a
sweep at f = 48 with the library BM25 defaults, so it should be re-confirmed at f = 600
with `K1 = 1.2` before being quoted as final.**

The ALS fit takes about 14 minutes on the full matrix. Only the twelve subjects' rows of
`U` are cached, alongside the full `V`: the complete `U` at 600 factors over 464,573 users
is 1.1 GB and no other row is ever used.

Two files are exported to `outputs/`, both intended as supplementary material:
`real_trace_recommendations.csv` (one row per song slot: minute, HR, %HRR, slope, energy
requested, track served with artist and its own energy, margin, rank in the pool) and
`real_trace_subjects.json` (per subject: the physiological parameters, the listening
history summary with cluster profile, the recommendation summary, and an explicit
statement that the two halves were paired arbitrarily).

### `v2_controller.py`

The %HRR `FuzzyController` and `EnergyCalculator` as an importable module, so notebook 10
does not create a third divergent copy. Notebook 2 develops and calibrates them; notebook
9 carries an inline copy because it is an adapted version of the original notebook, which
defined the classes a second time. **The rule base is unchanged from the original
system**; what changed is that the inputs are %HRR rather than %HRmax, and that the
derivative is a 3-minute least-squares slope rather than a 1-minute difference.

## Traceability of every published number

Worth having to hand, because the manuscript's figures come from three different
notebooks with three different evaluation sets.

| manuscript | value | source | users evaluated | notes |
|---|---|---|---|---|
| Table 1, ALS | 0.181 / 0.229 | nb7 cell 29 | 40,000 | actually 0.180535 / 0.228965 |
| Table 1, User-Based | 0.172 / 0.210 | nb7 cell 29 | 40,000 | 0.171706, `num_neighbors=160` |
| Table 1, Item-Based | 0.175 / 0.220 | nb7 cell 29 | 40,000 | 0.175067 |
| Table 2, ALS Only | 0.182 / 0.231 | nb8 | **4,000** | different subsample from Table 1 — this is the whole of the 0.181 vs 0.182 discrepancy |
| Table 2, Hybrid | 0.170 / 0.219 | nb8 | 4,000 | |
| §5.3.1, item-based binary / weighted | 0.173 / 0.157 | nb4 | | binary beats weighted |
| §5.3.2, user-based binary / weighted | 0.143 / 0.095 | nb5 | **10,000** | `num_neighbors=10`, the class default |
| §5.3.3, "best configuration" | — | nb6 cell 106 | validation | best MAP is `alpha=10` (0.179479); best NDCG is `alpha=9` (0.227481). The manuscript states `alpha=9`, i.e. the NDCG argmax, while quoting MAP. |

Three consequences for the response:

1. **Table 1 states that all three models were compared "using the same evaluation
   protocol".** Within notebook 7 that is true — same 40,000 users, same split. But
   §5.3.2 reports the same model on 10,000 users with the default neighbour count, and
   Table 1 reports it on 40,000 with 160. The 0.029 gap is configuration, not noise: the
   split-to-split standard deviation measured over ten splits in notebook 5 is 0.0004.
   The magnitude hierarchy is thread nondeterminism ~0.0001 < split-to-split 0.0004 <
   subset ~0.002 < **configuration 0.029**.
2. **Table 1 and Table 2 use different user subsamples** (40,000 and 4,000), so the
   0.181 and 0.182 are not the same quantity measured twice.
3. **`RANDOM_STATE` is not constant across the pipeline**: 147369 in notebook 1, 123 in
   2, 3, 7, 8 and 9, and 5482 in 4, 5 and 6. Any statement of the form "we used seed X"
   is wrong for some notebook.

## The BM25 parameters

Notebooks 6, 7, 8 and 9 all call `bm25_weight(matrix, K1=1.2, B=0.75)`. **These are not
the library defaults** — `implicit` defaults to `K1=100, B=0.8` — and the difference is
not cosmetic: `K1=1.2` saturates the play count almost to binary, `K1=100` leaves it
nearly linear. Given that the manuscript's own §5.3.1 finds binary beating weighted for
item-based CF, the strong saturation is doing real work.

The code is right everywhere. **The comment on the line in notebook 7 is wrong**: it says
`#We use K1 and B parameters as default values (K1=100, B=0.8)` while passing 1.2 and
0.75. Notebook 6's comment on the equivalent line is correct.

This matters beyond tidiness. An independent re-implementation (`../../repo_v2`) followed
that comment, used the library defaults, and got MAP\@20 = 0.1554 at 600 factors against
the published 0.181 — a 16 % gap with identical data, identical user count, identical
`factors`/`regularization`/`alpha`, and the same held-out protocol. The parameters are
now named once in `v2_helpers.BM25_K1/BM25_B` so nothing downstream has to guess.

## The overfitting claim in §5.3.3

> "The model showed increasing performance as the number of latent factors grew, up to
> approximately 500 factors. Beyond this point, performance declined, suggesting
> overfitting."

This is drawn from the wrong slice of the grid. The factor sweep (nb6 cell 88) was run
with **`alpha=40`**, giving 0.16640 / 0.16754 / 0.16758 / 0.16777 / **0.16827 at 600** /
0.16727 / 0.16693 / 0.16616 / 0.16547 for factors 400 → 800. The alpha sweep that came
*afterwards* then showed `alpha=40` to be clearly suboptimal — 0.16827 against 0.17948 at
`alpha=10`. Factors and alpha were tuned **sequentially and never jointly**, and the
factor sweep was never repeated at the selected alpha. The text also says ~500 while the
sweep's own maximum is at 600.

The joint grid added to notebook 6 is what settles this. Until it runs, the claim should
be stated as conditional on `alpha=40`.

## Still open

- Apply the transient-reference error and the wider dead band to notebook 2b, then
  rewrite its §6.1 and §6.5: as executed, its own headline metric favours the current
  design, which is not the defensible reading of its results.
- Re-measure the capacity curve with `K1=1.2, B=0.75`. The conclusion that MAP\@20 does
  not saturate was obtained with the library defaults and is **provisional**: the
  original's own sweep does peak and decline.
- Run the joint (factors × alpha) grid in notebook 6.
- Run the alpha sweep and the physiology-only baseline in notebook 8.
- **Re-confirm `alpha = 0.5` at f = 600 with `K1 = 1.2`.** It was chosen from a sweep at
  f = 48 with the library BM25 defaults, under a declared budget of 5 % of MAP\@20.
  Notebook 10 uses it as the operating point, so if the exchange rate moves, notebook 10
  moves with it.
- Supply `User Listening History_modified.csv`, `matrices/` and `models/`, or state in
  the paper that they are available on request. The raw `User Listening History.csv`
  (602 MB) does exist locally under `../../repo_v2/data/Million Song Dataset kaggle/`,
  and notebooks 1 and 10 derive the filtered file from it when it is reachable; neither
  file is tracked here.
- `repo_v2/reports/full_464573` was produced with the library's BM25 defaults, before
  `repo_v2/src/recsys.py` was corrected, and is therefore not comparable to the published
  figures. Its README now says so, but the report itself has not been regenerated.
