# Physiologically adaptive music recommendation — revised pipeline

Rebuild of the pipeline of *A Physiologically Adaptive Music Recommendation System for
Exercise Using Heart Rate Monitoring* (SMHL-D-26-01119), with five changes. The
architecture is unchanged: a fuzzy controller turns heart rate into a target music
energy, and a hybrid recommender picks a track. What changed is how the data is
generated, how intensity is normalised, how candidates are pooled, and how everything
is evaluated.

```
repo_v2/
├── run_pipeline.py        end-to-end driver, writes reports/
├── requirements.txt
├── src/
│   ├── physio.py          resting-HR model, HRR zones, ODE generator
│   ├── recsys.py          ALS, cluster hybrid, energy-quota pool
│   └── evaluation.py      splits, ranking accuracy, diversity metrics
├── data/                  inputs (see below)
└── reports/               generated tables and figures
```

Run with `python run_pipeline.py`. Takes about 15 s. Dependencies: numpy, pandas,
scipy, matplotlib — no compiled recommender library is required, ALS is implemented
directly.

---

## The five changes

### 1. ODE generator instead of i.i.d. beta sampling

The original generator drew `N = duration_in_minutes` **independent** values from a
single beta distribution fitted to each session's mean and an assumed spread. Validated
against 6,232 real FitRec sessions, that produces white noise: autocorrelation −0.01 at
one minute against +0.64 in real traces, and it overstates |Δ₆₀ₛ| by a factor of 1.6.
Since Δ₆₀ₛ is one of the two inputs of the fuzzy controller, that input carried no
physiological information.

The replacement integrates a first-order system driven by an intensity profile:

```
HR_{k+1} = a·HR_k + (1-a)·(HR_rest + x_k·reserve),    a = exp(-Δt/τ)
```

Two things make it work:

- **τ is sampled**, not fixed, from a lognormal whose spread has been **deconvolved of
  estimation error** — 34 % of the observed variance in log τ turned out to be
  measurement noise, so sampling the raw spread would make the cohort too heterogeneous.
- **The intensity profile carries an AR(1) fluctuation.** The ODE supplies temporal
  structure but not variability; without the AR(1) term the output is far too smooth.

`hr_mean` is a **required** argument. It cannot be derived from resting and maximal HR:
a generator *specifies* the intensity, it does not infer it.

### 2. %HRR zones with a sampled resting HR

Zones now use the Karvonen fraction, `x = (HR − HR_rest)/(HR_max − HR_rest)`, which is
affine with the correct intercept; `%HRmax` is linear through the origin and implies
HR = 0 at zero intensity.

Resting HR is **sampled per user** rather than defaulting to 60 bpm. The estimator is
the per-user minimum of the per-session minima, fitted on 157 FitRec users:

| | p10 | median | p90 |
|---|---|---|---|
| resting HR | 54 | **67** | 90 bpm |
| ratio r = HR_rest/HR_max | 0.280 | **0.366** | 0.487 |

This matters because the sign of the %HRmax bias flips at r ≈ 0.40–0.43: the sampled
range straddles that threshold, whereas a constant 60 bpm puts the entire cohort on one
side of it. Measured on the pipeline:

- **26.4 %** of heart-rate states fall in a different zone under %HRmax than under %HRR;
- **24.0 %** differ between sampled resting HR and the fixed 60 — that is what the
  constant was hiding.

The reserve **ratio** is sampled rather than resting HR on its own, so the implied
reserve is always physiological.

> The estimator is an **upper bound** on true resting HR: sessions rarely start at true
> rest. Two alternatives were tested and rejected. Fitting the recovery asymptote of the
> ODE on cool-downs — the apparently more principled option — returns a median of
> 112 bpm across 2,311 sessions, 45 bpm above this estimator, because heart rate does
> not return to rest within a session; the fit converges on the post-exercise plateau. A
> literature-based population distribution carries no per-user information. The bias
> here is a few bpm, small enough for the ACSM cut-offs to remain meaningful.

### 3. Candidate pool with a minimum per energy band

The controller asks for **one** target energy at a time, so the output does not need to
be spread across energies — the **pool** does. Otherwise the requested energy may simply
not be available and the system silently serves the nearest thing.

The offline pool takes the top 300 by hybrid score, then tops up any 0.1-wide energy
band holding fewer than **5** tracks with the best-scoring tracks from that band.

**The cost of the quota is reported**, since forcing coverage means serving tracks the
user ranks lower:

| | preference percentile (0 = best for this user) |
|---|---|
| tracks entering on merit | **4.77 %** |
| tracks entering on quota | **11.93 %** (p90 12.59 %) |

122 of 247 users needed a top-up; the median number of tracks added was 0 and the mean
1.2. No user had an unfillable band. The online step still reports a `fallback` flag
when nothing lies within the energy tolerance, so degradation stays visible.

### 4. Three-way split

Users hold out two interactions each: one for **validation**, one for **test**. α is
chosen on validation and only then reported on test. This is needed precisely because α
is selected by sweeping — picking it on the test set would be optimising on the
evaluation data. Reviewer 1 asked explicitly whether a separate validation set was used.

### 5. MAP@20 against diversity across α

`reports/alpha_map_vs_diversity.png` plots both on twin axes, with the validation-chosen
α marked. `reports/alpha_sweep.csv` has the full table.

Note that **α = 0 is plain ALS**, so the hybrid is not a separate system but one end of
a continuum; the figure subsumes the two-system comparison the original paper reports.

---

## What the current numbers say

On the data shipped here, the diversity claim **does not reproduce**:

| α | test MAP@20 | distinct artists@20 | ILD |
|---|---|---|---|
| 0 (ALS) | 0.0176 | 15.84 | **3.307** |
| 1.0 | 0.0222 | 16.04 | 2.990 |
| 2.0 | 0.0194 | 16.35 | **2.775** |

Artist diversity moves by a fraction of one artist out of twenty, and **sonic diversity
falls monotonically with α**. That is structural rather than statistical: the hybrid
boosts tracks in the clusters the user already listens to, which concentrates the list
in one region of the audio-feature space. Validation selects **α = 0**.

**This must not be written into the manuscript as it stands.** The repository only ships
the reduced 247-user interaction file; the paper's models were trained on 464,573 users.
At that scale ALS concentrates on a few popular artists far more strongly, and the
qualitative observation that motivated the hybrid may well hold. Here ALS already
returns 15.8 distinct artists out of 20 — there is almost no headroom. The right move is
to re-run the sweep on the full interaction matrix before claiming anything.

---

## Known gaps

- **Generator calibration hit its grid boundary.** `sigma_x` and `meas_noise` were fitted
  on FitRec training users, but the optimum landed at the edge of the search range and
  the resulting autocorrelation (0.81) is still above the real target (0.66). The grid
  needs widening.
- **The full interaction matrix is not in the repository**, only the reduced one. See
  above.
- **FitRec is not a gym dataset.** It is an outdoor sports app; the closest modality is
  indoor cycling. HR kinetics transfer, but this should be declared as an assumption.
- **The fuzzy controller itself is not re-implemented here.** The pipeline supplies its
  inputs (zones from %HRR) and consumes its output (target energy), but characterising
  what the controller emits over real traces — which is what breaks the circularity
  Reviewer 1 objected to — is still pending.

## Data

| file | source |
|---|---|
| `User_Listening_History_reduced.csv` | original repository (247 users) |
| `Music_Info.csv` | original repository, Million Song Dataset + Spotify + Last.fm |
| `track_clusters.csv` | original repository, k-means over PCA audio features |
| `fitrec_meta.csv` | derived from FitRec (Ni et al., 2019), per-session metadata |

The **Gym Members Exercise Dataset** is deliberately not used. Its heart-rate columns are
synthetic and physiologically incoherent: maximal HR does not decline with age
(r = −0.017, against the 29 bpm drop Tanaka predicts over its age range), peak and mean
HR of the same session are uncorrelated (r = −0.040), and 8 cardio sessions have a mean
HR above their own maximum. In the same file calories correlate 0.908 with duration and
BMI 0.853 with weight, so the incoherence is specific to the heart-rate columns. Kaggle
states the data is generated.
