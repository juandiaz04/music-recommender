"""Generate `System_v2/10. Real trace recommendations.ipynb`."""
from __future__ import annotations

import io
import json
import os

DST = os.path.join("TFM-Music-Recommendation-System", "System_v2",
                   "10. Real trace recommendations.ipynb")


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": t.splitlines(keepends=True)}


CELLS = []
A = CELLS.append

A(md("""\
# 10. Real traces and the recommendations they produce

What this notebook does: takes **real heart-rate recordings** from FitRec, runs the %HRR
fuzzy controller over them minute by minute, and records the track the full hybrid
recommender actually serves at each song slot. The output is a per-minute table and a
JSON description of every subject, both exported so they can be shipped as supplementary
material.

**Two panels.** The `demo` panel takes twelve sessions selected on heart rate alone,
which is all the controller ever sees, and shows the system turning each recording into a
concrete sequence of tracks. The `comparativa` panel takes six sessions that also have an
identified time constant, and runs the whole chain **twice** on each: once on the measured
trace and once on the trace the ODE produces when driven by the real speed. Same subject,
same candidate pool, same ranking; only the heart rate differs.

**What it demonstrates.** The first panel, that the system produces recommendations
coherent with a real physiological recording. This is what Reviewer 1's first comment asks
for. The second panel goes further and puts a number on the objection behind it: how much
of the published result depended on the traces being synthetic. If the playlist served
from a simulated trace barely overlaps the one served from the measurement, then an
evaluation run on synthetic traces was measuring the generator.

**What it does not demonstrate, and does not assume.** That the music changes the heart
rate. The trace is a historical recording: the system reads it and does not alter it.
The loop is open, exactly as in `2b.Intensity control experiment.ipynb`, and the
meta-analytic evidence for an effect of music on heart rate is small and not significant
(g = 0.07, 95 % CI [-0.03, 0.16]; Terry et al., 2020, *Psychological Bulletin* 146(2)).
The expected effects are on perceived exertion and affect, which is why heart rate is
usable here as an uncontaminated control signal.

**The subjects are composites.** No person in these data contributes both a heart-rate
recording and a listening history, so each "subject" pairs a real FitRec session with a
real listening history from the Million Song Dataset. The pairing is arbitrary, by
position, and is recorded explicitly in the exported JSON.

**Operating point**: `f = 600` latent factors, `alpha = 0.5`. Both come from
`v2_helpers`, where the reasoning and the caveat on `alpha` are documented.
"""))

A(code("""\
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from implicit.als import AlternatingLeastSquares
from implicit.nearest_neighbours import bm25_weight

sys.path.insert(0, os.path.dirname(os.path.abspath('v2_helpers.py')))
import v2_helpers as v2
import v2_controller as vc

FACTORS = v2.FACTORS          # 600
ALPHA = v2.ALPHA              # 0.5
RANDOM_STATE = 123
REG = 1.0
ALPHA_CONF = 9                # ALS confidence scaling, as the original work
POOL_SIZE, MIN_PER_BAND = 300, 5
# Como se define HR_rest. 'fitrec' usa el campo del conjunto de datos, que vale 60 ppm
# para los 623 usuarios y por tanto no individualiza nada. 'observada' usa el suelo de
# frecuencia cardiaca de cada usuario a lo largo de sus propias grabaciones, que SI es
# individual. Ojo con el nombre: no es frecuencia de reposo, porque el minimo de una
# sesion de ejercicio es un calentamiento o una parada, no un reposo; es una COTA
# SUPERIOR de la de reposo. Se usa el percentil 10 de los minimos por sesion y no el
# minimo global, porque un unico fallo de sensor fijaria el suelo: el 4 % de los usuarios
# tiene algun minimo por debajo de 45 ppm, y con el p10 ese porcentaje baja al 1 %.
HR_REST_MODE = 'observada'
HR_REST_MIN_SESIONES = 3      # con menos grabaciones el suelo no es estimable
HR_REST_SUELO = 35.0          # cota fisiologica; por debajo es fallo de sensor

K_SESSIONS = 12               # panel 'demo': real traces, selected on HR alone
K_COMPARE = 6                 # panel 'comparativa': real vs ODE-simulated, needs tau

# Las trazas de FitRec vivian en una carpeta HERMANA del repositorio, asi que la ruta
# relativa solo funcionaba en la maquina donde se escribio. Se busca en varios sitios y
# se falla con un mensaje que dice exactamente que copiar y donde.
FITREC_FILES = ('fitrec_meta.csv', 'fitrec_traces_10s.csv.gz', 'pipeline_ajustes.csv')
FITREC_CAND = [os.environ.get('FITREC_DIR'),
               os.path.join('data', 'fitrec'),
               os.path.join('..', '..', 'fc_mejoras', 'data'),
               os.path.join('..', 'fc_mejoras', 'data'),
               os.path.join('..', '..', '..', 'fc_mejoras', 'data')]
DIR_FC = next((d for d in FITREC_CAND
               if d and all(os.path.exists(os.path.join(d, f)) for f in FITREC_FILES)), None)
if DIR_FC is None:
    aviso = ["No se encuentran las trazas de FitRec. Hacen falta los tres ficheros:"]
    aviso += [f"    {f}" for f in FITREC_FILES]
    aviso += ["Unos 15 MB en total; los produce",
              "fc_mejoras/validacion_modulo_fisiologico.ipynb.",
              "Ponlos en System_v2/data/fitrec/, o exporta FITREC_DIR a su carpeta.",
              "Buscado en: " + ", ".join(repr(d) for d in FITREC_CAND if d)]
    raise FileNotFoundError(os.linesep.join(aviso))
print(f"trazas de FitRec en: {DIR_FC}")

DIR_DATA = 'data'
DIR_OUT = 'outputs'
os.makedirs(DIR_OUT, exist_ok=True)

np.random.seed(RANDOM_STATE)
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9, 'axes.grid': True, 'grid.alpha': .3})
print(f"f = {FACTORS} | alpha = {ALPHA} | BM25 K1={v2.BM25_K1}, B={v2.BM25_B}")"""))

A(md("""\
## 1. Real traces

`fitrec_traces_10s.csv.gz` holds the recordings resampled to a fixed 10-second grid;
`fitrec_meta.csv` holds one row per session, including each user's own HR_max taken from
their history rather than from an age formula. `pipeline_ajustes.csv` holds the time
constant identified per session by ARX, which is reported for context but is **not** used
to generate anything here -- these traces are measured, not simulated.
"""))

A(code("""\
meta = pd.read_csv(os.path.join(DIR_FC, 'fitrec_meta.csv'))
traces = pd.read_csv(os.path.join(DIR_FC, 'fitrec_traces_10s.csv.gz'))
fits = pd.read_csv(os.path.join(DIR_FC, 'pipeline_ajustes.csv'))
for df in (meta, traces, fits):
    df['session_id'] = df['session_id'].astype(str)

print(f"{len(meta):,} sesiones | {len(traces):,} muestras a 10 s | "
      f"{meta.user_id.nunique()} usuarios | {meta.sport.nunique()} deportes")

# HR_rest is 60 bpm for every user in FitRec: a dataset default, not a measurement.
# The reserve is therefore individualised only through HR_max.
print(f"\\nhr_rest_user: {meta.hr_rest_user.nunique()} valor(es) distinto(s) "
      f"-> {sorted(meta.hr_rest_user.dropna().unique())[:5]}")
print(f"hr_max_user : {meta.hr_max_user.nunique()} valores distintos, "
      f"rango {meta.hr_max_user.min():.0f}-{meta.hr_max_user.max():.0f}")
meta.head(3)"""))

A(md("""\
## 2. Choosing the sessions

Stratified rather than random, so the demonstration spans the axes a reviewer would ask
about: sport, duration, and mean intensity. Picking at random from 6,232 sessions would
almost certainly return a dozen indoor-cycling sessions of similar length, since that is
what the dataset is mostly made of.
"""))

A(code("""\
# --- HR_rest ------------------------------------------------------------------
# El campo del conjunto de datos vale 60 para todo el mundo; comprobado en la celda
# anterior. Con 'observada' se sustituye por el suelo propio de cada usuario.
porses = meta.dropna(subset=['hr_min']).groupby('user_id').hr_min
suelo = porses.agg(n='size', p10=lambda v: np.percentile(v, 10), minimo='min')
suelo = suelo[suelo.n >= HR_REST_MIN_SESIONES]
suelo['estimado'] = suelo.p10.clip(lower=HR_REST_SUELO)

meta['hr_rest_fitrec'] = meta.hr_rest_user
meta['hr_rest_observada'] = meta.user_id.map(suelo.estimado)
if HR_REST_MODE == 'observada':
    meta['hr_rest_user'] = meta.hr_rest_observada
cob = meta.hr_rest_user.notna().mean()
print(f"HR_rest en modo '{HR_REST_MODE}': disponible en {100*cob:.0f} % de las filas")
if HR_REST_MODE == 'observada':
    d = suelo.estimado
    print(f"  suelo por usuario (n={len(d)}): mediana {d.median():.1f} ppm, "
          f"p10 {np.percentile(d, 10):.1f}, p90 {np.percentile(d, 90):.1f}, "
          f"rango {d.min():.0f}-{d.max():.0f}")
    print(f"  por encima de 60 ppm en {100*(d > 60).mean():.0f} % de los usuarios, "
          f"por debajo en {100*(d < 60).mean():.0f} %")
    print("  NOTA: es el suelo observado en ENTRENAMIENTO, una cota superior de la FC de")
    print("  reposo, no una medida de reposo. No debe llamarse HR_rest en el articulo sin")
    print("  decir esto.")

usable = meta[(meta.n >= 20) & meta.hr_max_user.notna() & meta.hr_rest_user.notna()
              & (meta.hr_max_user > meta.hr_rest_user)].copy()
usable['reserva'] = usable.hr_max_user - usable.hr_rest_user
usable['hrr_avg'] = (usable.hr_avg - usable.hr_rest_user) / usable.reserva
usable['dur_min'] = usable.dur_s / 60.0
usable = usable[(usable.hrr_avg > 0) & (usable.hrr_avg < 1.2)]
print(f"sesiones utilizables: {len(usable):,}")

# Estratos: deporte (los mas frecuentes) x tercil de intensidad media
usable['banda'] = pd.qcut(usable.hrr_avg, 3, labels=['suave', 'media', 'intensa'])
top_sports = usable.sport.value_counts().head(4).index.tolist()
rng = np.random.default_rng(RANDOM_STATE)

elegidas = []
for sp in top_sports:
    for banda in ['suave', 'media', 'intensa']:
        cand = usable[(usable.sport == sp) & (usable.banda == banda)]
        if len(cand) == 0:
            continue
        # la mas cercana a la duracion mediana del estrato, para evitar extremos raros
        obj = cand.dur_min.median()
        elegidas.append(cand.iloc[(cand.dur_min - obj).abs().argsort().iloc[0]].name)
DEMO = usable.loc[sorted(set(elegidas))].head(K_SESSIONS).copy()
DEMO['panel'] = 'demo'

# Segundo panel: sesiones que SI tienen tau, para comparar la traza medida con la que la
# EDO habria generado. Es la pregunta de la circularidad en forma medible: si la lista
# servida a partir de una traza simulada se parece poco a la servida a partir de la
# medida, evaluar sobre trazas sintetizadas medía el generador y no el sistema.
R2 = fits.set_index('session_id').r2_libre
CON_TAU = usable[usable.session_id.isin(set(fits.session_id))].copy()
elegidas_c = []
for sp in CON_TAU.sport.value_counts().head(K_COMPARE).index:
    cand = CON_TAU[CON_TAU.sport == sp].assign(r2=lambda d: d.session_id.map(R2))
    # la de mejor ajuste libre de su modalidad: si la EDO no reprodujese NINGUNA traza,
    # la comparativa no diria nada sobre el generador, solo sobre un ajuste malo
    elegidas_c.append(cand.sort_values('r2', ascending=False).index[0])
CMP = CON_TAU.loc[elegidas_c].copy()
CMP['panel'] = 'comparativa'

SEL = pd.concat([DEMO, CMP]).reset_index(drop=True)

# tau se identifica ajustando tau*dHR/dt = K*u - HR, lo que exige una entrada exogena u.
# La unica que trae FitRec es la velocidad, presente en 963 de las 6.232 sesiones; de
# esas convergieron 940, y NINGUNA sesion sin velocidad tiene tau. Aqui se selecciona por
# frecuencia cardiaca sola, que es lo unico que ve el controlador, asi que faltara en casi
# todas. No se rellena con la mediana del deporte: el deporte explica solo el 15 % de la
# varianza de log(tau), y dentro de indoor cycling (n=306) tau va de 72 a 396 s entre el
# p10 y el p90. Nada de este cuaderno depende de tau: las trazas estan medidas.
TAU = fits.groupby('session_id').tau.median()
SEL['tau_s'] = SEL.session_id.map(TAU)
print(f"tau disponible en {SEL.tau_s.notna().sum()} de {len(SEL)} "
      f"(el ajuste ARX cubre {fits.session_id.nunique():,} de {len(meta):,} sesiones)")
SEL['r2_libre'] = SEL.session_id.map(R2)
print(f"\\nseleccionadas {len(SEL)}: {int((SEL.panel=='demo').sum())} de demostracion, "
      f"{int((SEL.panel=='comparativa').sum())} de comparativa")
SEL[['session_id', 'panel', 'sport', 'banda', 'dur_min', 'hr_avg', 'hr_max_user',
     'hrr_avg', 'tau_s', 'r2_libre']].round(3)"""))

A(md("""\
## 3. One minute per sample

The controller works in minutes, because its slope window is three minutes and the song
slots are of that order. The traces are on a 10-second grid, so take every sixth sample.
No smoothing: the measurement noise is part of what the controller has to cope with, and
removing it here would flatter the result.
"""))

A(code("""\
SERIES = {}
m = traces[traces.t % 60 == 0].sort_values(['session_id', 't'])
for sid in SEL.session_id:
    g = m[m.session_id == sid]
    hr = g.hr.to_numpy(dtype=float)
    hr = hr[np.isfinite(hr)]
    SERIES[sid] = hr

for sid, hr in SERIES.items():
    r = SEL[SEL.session_id == sid].iloc[0]
    print(f"  {sid}  {r.panel:<11} {r.sport:<18} {len(hr):>3} min  "
          f"FC {hr.min():.0f}-{hr.max():.0f} (media {hr.mean():.0f})")"""))

A(md("""### The simulated counterpart, where tau exists

For the `comparativa` panel the identified model is run **free**, that is, fed only the
real speed and its own previous output, never the measured heart rate:

$$\\hat{HR}[i+1] = a\\,\\hat{HR}[i] + (1-a)\\,K\\,u[i] + c,\\qquad a = e^{-\\Delta t/\\tau}$$

with `a`, `K`, `c` taken from `pipeline_ajustes.csv` and `dt = 10 s`. This is the same
`simular_libre` the identification notebook uses to report `r2_libre`, so the number here
is comparable to the one published there.

Free simulation, not one-step prediction, is the honest choice: one-step prediction is
dominated by the previous *measured* sample and would look excellent while telling us
nothing about whether the model can stand in for a real trace.
"""))

A(code("""DT = 10.0                                  # la rejilla de las trazas

def simular_libre(a, k, c, hr0, u):
    out = np.empty(len(u)); out[0] = hr0
    for i in range(len(u) - 1):
        out[i + 1] = a * out[i] + (1 - a) * (k * u[i]) + c
    return out

SIM, SIMINFO = {}, {}
g10 = traces.sort_values(['session_id', 't'])
par = fits.set_index('session_id')[['a', 'k', 'c', 'tau', 'r2_libre']]

for sid in SEL.loc[SEL.panel == 'comparativa', 'session_id']:
    g = g10[g10.session_id == sid]
    hr10 = g.hr.to_numpy(float)
    u10 = g.speed.to_numpy(float)
    t10 = g.t.to_numpy(float)
    ok = np.isfinite(hr10) & np.isfinite(u10)
    hr10, u10, t10 = hr10[ok], u10[ok], t10[ok]
    pr = par.loc[sid]
    sim10 = simular_libre(pr.a, pr.k, pr.c, hr10[0], u10)
    # r2 en simulacion libre, en la misma rejilla de 10 s que el cuaderno de ajuste
    r2 = 1 - np.sum((hr10 - sim10) ** 2) / np.sum((hr10 - hr10.mean()) ** 2)
    paso = t10 % 60 == 0
    SIM[sid] = sim10[paso]
    SIMINFO[sid] = dict(tau=float(pr.tau), a=float(pr.a), k=float(pr.k), c=float(pr.c),
                        r2_aqui=float(r2), r2_publicado=float(pr.r2_libre),
                        rmse=float(np.sqrt(np.mean((hr10 - sim10) ** 2))),
                        n10=int(len(hr10)))
    print(f"  {sid}  tau {pr.tau:6.1f} s  r2 {r2:+.3f} (publicado {pr.r2_libre:+.3f})  "
          f"RMSE {SIMINFO[sid]['rmse']:5.1f} ppm  -> {len(SIM[sid])} min simulados")

# La traza simulada puede quedar mas corta o mas larga en minutos que la medida si hay
# huecos; se recorta a la comun para que los huecos de cancion sean los mismos.
for sid in SIM:
    n = min(len(SIM[sid]), len(SERIES[sid]))
    SIM[sid], SERIES[sid] = SIM[sid][:n], SERIES[sid][:n]
print(f"\\nsimuladas {len(SIM)} sesiones")"""))

A(md("""\
## 4. The music side, and the composite subjects

The listening histories, the catalogue and the clusters are loaded exactly as the rest of
the pipeline loads them, so the recommender here is the same recommender. Each real trace
is then paired with one listening history.

**The pairing is arbitrary**, and nothing links this person's fitness data to that
person's music taste, because no subject provides both. It is not, however, taken at
random: the twelve histories are drawn at regular quantiles of the history-length
distribution, so they span it from the thinnest to the richest. The reason is that
notebook 1's filter only requires more than five plays, so the typical history in this
dataset is very short, and twelve taken off the front would all have been short. Spanning
the axis shows what the collaborative part does with a thin profile *and* with a rich one.
The exported JSON records the pairing and the history size per subject.
"""))

A(code("""\
# El historial filtrado lo escribe el cuaderno 1. Si no esta, se deriva del bruto; si
# tampoco esta el bruto (602 MB, fuera del repositorio), se cae al reducido, y entonces
# el recomendador se ajusta sobre una fraccion del catalogo y NO es el del articulo.
CAND_MOD = os.path.join(DIR_DATA, 'User Listening History_modified.csv')
CAND_RAW = [os.path.join(DIR_DATA, 'Million Song Dataset kaggle', 'User Listening History.csv'),
            os.path.join('..', '..', 'repo_v2', 'data', 'Million Song Dataset kaggle',
                         'User Listening History.csv')]
if os.path.exists(CAND_MOD):
    hist = pd.read_csv(CAND_MOD)
    print(f"historial filtrado: {CAND_MOD}")
elif any(os.path.exists(c) for c in CAND_RAW):
    raw = next(c for c in CAND_RAW if os.path.exists(c))
    hist = pd.read_csv(raw)
    vc_ = hist.user_id.value_counts()
    hist = hist[hist.user_id.isin(vc_[vc_ > 5].index)].reset_index(drop=True)
    hist.to_csv(CAND_MOD, index=False)
    print(f"derivado del bruto {raw} y escrito en {CAND_MOD}")
else:
    hist = pd.read_csv(os.path.join(DIR_DATA, 'User Listening History_reduced.csv'))
    print("AVISO: solo esta el historial REDUCIDO. El modelo que sale de aqui NO es el "
          "del articulo; sirve para comprobar la mecanica, no las cifras.")

music = pd.read_csv(os.path.join(DIR_DATA, 'Million Song Dataset kaggle', 'Music Info.csv')
                    ).drop_duplicates('track_id')
clus = pd.read_csv(os.path.join(DIR_DATA, 'track_clusters.csv'))
clus.columns = ['track_id', 'cluster']

counts = hist.user_id.value_counts()
hist = hist[hist.user_id.isin(counts[counts >= 6].index)].copy()
hist = hist.merge(music[['track_id', 'artist', 'energy', 'duration_ms']], on='track_id', how='left')
hist = hist.merge(clus, on='track_id', how='left').dropna(subset=['artist', 'energy', 'cluster'])

users = np.sort(hist.user_id.unique())
tracks = np.sort(hist.track_id.unique())
uix = {u: i for i, u in enumerate(users)}
tix = {t: i for i, t in enumerate(tracks)}
print(f"interacciones {len(hist):,} | usuarios {len(users):,} | pistas {len(tracks):,}")

R = sparse.csr_matrix((hist.playcount.astype(float),
                       (hist.user_id.map(uix), hist.track_id.map(tix))),
                      shape=(len(users), len(tracks)))
mi = music.set_index('track_id')
ENERGY = mi.loc[tracks, 'energy'].astype(float).to_numpy()
ARTIST = mi.loc[tracks, 'artist'].to_numpy()
NAME = mi.loc[tracks, 'name'].to_numpy()
DUR_MS = mi.loc[tracks, 'duration_ms'].astype(float).to_numpy()
CLUSTER = clus.set_index('track_id').loc[tracks, 'cluster'].astype(int).to_numpy()
N_CL = int(clus.cluster.max()) + 1
PROF = v2.cluster_profile(hist, users, N_CL)

# El emparejamiento sigue siendo arbitrario, pero NO por la posicion cruda: tomar los
# primeros usuarios por id da los 12 mas cortos que haya alli por casualidad, y el filtro
# del cuaderno 1 solo exige mas de 5 escuchas, asi que el historial tipico es muy corto.
# Se recorre en su lugar la distribucion de longitud de historial a cuantiles regulares,
# de modo que los 12 sujetos la cubren de punta a punta. Sigue sin significar nada, pero
# ahora se ve que pasa con un historial fino y con uno rico en vez de solo con el fino.
n_por_usuario = hist.user_id.value_counts().sort_index()      # orden estable por id
orden = n_por_usuario.sort_values(kind='mergesort').index.to_numpy()
pos = np.linspace(0, len(orden) - 1, len(SEL)).round().astype(int)
SEL['user_id'] = orden[pos]
SEL['user_index'] = [uix[u] for u in SEL.user_id]
SEL['n_hist'] = [int(n_por_usuario[u]) for u in SEL.user_id]
print(f"historial por sujeto: {SEL.n_hist.tolist()}  "
      f"(mediana del catalogo {int(n_por_usuario.median())})")
print(f"\\nperfil de clusters: {PROF.shape} | emparejados {len(SEL)} sujetos compuestos")"""))

A(md("""\
## 5. ALS at 600 factors

**This is the expensive cell**: about 14 minutes on the full matrix on one CPU thread.
The fit is cached to `outputs/` so re-running the notebook does not repeat it.

`alpha` here is ALS's own confidence scaling (`c = 1 + alpha * r`), fixed at 9 as in the
original work. It is a different parameter from the re-ranking weight `ALPHA = 0.5`, and
conflating the two is easy because the notebooks and the manuscript both call them alpha.
"""))

A(code("""\
SUF = f'f{FACTORS}_a{ALPHA_CONF}_r{REG}'
CACHE_U = os.path.join(DIR_OUT, f'als_{SUF}_U.npy')
CACHE_V = os.path.join(DIR_OUT, f'als_{SUF}_V.npy')

# U completa son 1,1 GB a 600 factores sobre 464.573 usuarios, asi que se guarda en un
# .npy aparte y se abre con mmap: solo se leen de disco las filas de los sujetos. Antes
# se guardaban solo esas filas, pero entonces la cache dependia de la seleccion y
# cualquier cambio obligaba a repetir el ajuste de 14 minutos. La clave es ahora el punto
# de operacion y el tamano de la matriz, nada mas.
def _dense(x):
    return np.asarray(x.to_numpy() if hasattr(x, 'to_numpy') else x, dtype=np.float32)

reuse = False
if os.path.exists(CACHE_U) and os.path.exists(CACHE_V):
    U = np.load(CACHE_U, mmap_mode='r')
    V = np.load(CACHE_V)
    if U.shape == (len(users), FACTORS) and V.shape == (len(tracks), FACTORS):
        reuse = True
        print(f"factores reutilizados de {CACHE_U} (mmap) y {CACHE_V}")
    else:
        print(f"la cache no cuadra con la matriz actual "
              f"(U {U.shape} vs {(len(users), FACTORS)}): se reajusta")

if not reuse:
    Rw = bm25_weight(R, K1=v2.BM25_K1, B=v2.BM25_B).tocsr()
    model = AlternatingLeastSquares(factors=FACTORS, regularization=REG, alpha=ALPHA_CONF,
                                    iterations=20, num_threads=0, random_state=RANDOM_STATE)
    model.fit(Rw)                                    # ~14 min sobre la matriz completa
    np.save(CACHE_V, _dense(model.item_factors))
    np.save(CACHE_U, _dense(model.user_factors))
    del model
    U = np.load(CACHE_U, mmap_mode='r')
    V = np.load(CACHE_V)
    print(f"ajustado y guardado en {CACHE_U} y {CACHE_V}")

# se materializan solo las filas que se usan
U_SEL = np.asarray(U[SEL.user_index.to_numpy()])
UROW = {int(ui): r for r, ui in enumerate(SEL.user_index)}
print(f"U {U.shape} -> U_sel {U_SEL.shape} | V {V.shape}")"""))

A(md("""\
## 6. Serving a session

For each subject: score the catalogue, build the energy-quota candidate pool, re-rank it
with `base + ALPHA * cluster_bonus`, and then walk the real trace. At each song slot the
controller asks for an energy and the nearest unused candidate is served; the session
clock advances by the track's real duration.

`margen` records how far from the requested energy the served track actually was. It is
the diagnostic that matters: if it is routinely large, the pool does not cover the energy
axis and the system is silently serving whatever is nearest.
"""))

A(code("""\
def servir(sub, hr, fuente='real'):
    ui = int(sub.user_index)
    s = U_SEL[UROW[ui]] @ V.T
    pool, info = v2.build_pool(s, ENERGY, R[ui].indices,
                               pool_size=POOL_SIZE, min_per_band=MIN_PER_BAND)
    hs = v2.hybrid_scores(s, pool, PROF[ui], CLUSTER, ALPHA)
    ranked = v2.top_k_of(pool, hs, len(pool))           # deterministico en empates
    rank_of = {int(t): r for r, t in enumerate(ranked)}

    row = {'HR_rest': sub.hr_rest_user, 'HR_max': sub.hr_max_user}
    ec = vc.EnergyCalculator(row, hr, fuzzy_controller=FC)
    usados, filas = set(), []
    while True:
        minuto = ec.get_session_minute()
        pedida = ec.calculate_energy()
        if pedida == -1:
            break
        libres = np.array([t for t in ranked if t not in usados])
        if len(libres) == 0:
            break
        d = np.abs(ENERGY[libres] - pedida)
        # el mas cercano; empates por mejor posicion en el ranking hibrido
        best = libres[np.lexsort(([rank_of[int(t)] for t in libres], d))[0]]
        usados.add(int(best))
        dur_min = max(1, int(round(DUR_MS[best] / 60000.0)))
        filas.append(dict(
            session_id=sub.session_id, panel=sub.panel, source=fuente,
            sport=sub.sport, user_id=sub.user_id, minute=minuto, hr=float(hr[min(minuto, len(hr) - 1)]),
            hrr=float(ec.hrr(minuto)), slope=float(ec._slope(minuto)),
            energy_requested=float(pedida), track_id=tracks[best],
            track_name=NAME[best], artist=ARTIST[best],
            energy_served=float(ENERGY[best]),
            margen=float(abs(ENERGY[best] - pedida)),
            rank_in_pool=int(rank_of[int(best)]),
            duration_min=dur_min))
        if ec.pass_song_duration(dur_min) == -1:
            break
    return filas, info


FC = vc.FuzzyController()
filas, POOL_INFO = [], {}
for _, sub in SEL.iterrows():
    f, info = servir(sub, SERIES[sub.session_id], 'real')
    filas.extend(f)
    POOL_INFO[sub.session_id] = info
    extra = ''
    if sub.panel == 'comparativa':
        # MISMO sujeto, MISMO pozo, MISMO reordenado: lo unico que cambia es la traza.
        # Asi la diferencia en la lista servida es atribuible a la traza y a nada mas.
        fs, _ = servir(sub, SIM[sub.session_id], 'simulada')
        filas.extend(fs)
        extra = f" | simulada {len(fs):>2}"
    print(f"  {sub.session_id}  {sub.panel:<11} {sub.sport:<18} {len(f):>2} canciones"
          f"{extra}  margen medio {np.mean([r['margen'] for r in f]):.3f}")

REC = pd.DataFrame(filas)
print(f"\\n{len(REC)} filas: {int((REC.source=='real').sum())} de trazas medidas, "
      f"{int((REC.source=='simulada').sum())} de trazas simuladas")"""))

A(md("## 7. What the system served"))

A(code("""\
pd.set_option('display.width', 200, 'display.max_columns', 30)
REAL = REC[REC.source == 'real']
ej = REAL[REAL.session_id == SEL.session_id.iloc[0]]
print(f"Sesion {ej.session_id.iloc[0]} ({ej.sport.iloc[0]})")
ej[['minute', 'hr', 'hrr', 'slope', 'energy_requested', 'track_name', 'artist',
    'energy_served', 'margen']].round(3)"""))

A(code("""\
resumen = (REAL.groupby(['session_id', 'panel', 'sport'])
           .agg(canciones=('track_id', 'size'),
                artistas=('artist', 'nunique'),
                hrr_medio=('hrr', 'mean'),
                energia_pedida=('energy_requested', 'mean'),
                energia_servida=('energy_served', 'mean'),
                margen_medio=('margen', 'mean'),
                margen_p90=('margen', lambda v: np.percentile(v, 90)),
                rank_medio=('rank_in_pool', 'mean'))
           .reset_index())
display(resumen.round(3))

print(f"margen global: medio {REAL.margen.mean():.4f}  p90 {np.percentile(REAL.margen, 90):.4f}  "
      f"max {REAL.margen.max():.4f}")
print(f"correlacion %FCR vs energia pedida: {REAL.hrr.corr(REAL.energy_requested):+.3f}")
print(f"cuota del pozo: {np.mean([i['quota_n'] for i in POOL_INFO.values()]):.1f} pistas "
      f"de {np.mean([i['pool_size'] for i in POOL_INFO.values()]):.0f} entraron por cuota")"""))

A(md("""\
### Figures

Left: the real trace with the energy served overlaid, for the first four sessions. Right:
requested against served energy over every slot, which is where a pool that does not
cover the energy axis would show up as points off the diagonal.
"""))

A(code("""\
sids = SEL.loc[SEL.panel == 'demo', 'session_id'].tolist()[:4]
fig, ax = plt.subplots(2, 2, figsize=(13, 6))
for a, sid in zip(ax.ravel(), sids):
    d = REAL[REAL.session_id == sid]
    hr = SERIES[sid]
    sub = SEL[SEL.session_id == sid].iloc[0]
    res = sub.hr_max_user - sub.hr_rest_user
    a.plot(np.arange(len(hr)), (hr - sub.hr_rest_user) / res, lw=1.2, label='%FCR real')
    a.step(d.minute, d.energy_requested, where='post', lw=1.3, label='energia pedida')
    a.step(d.minute, d.energy_served, where='post', lw=1.1, ls='--', label='energia servida')
    a.set(title=f"{sid} - {sub.sport}", xlabel='minuto', ylim=(0, 1.05))
    a.legend(fontsize=7)
ax[0, 0].set_ylabel('fraccion'); ax[1, 0].set_ylabel('fraccion')
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].scatter(REAL.energy_requested, REAL.energy_served, s=14, alpha=.6)
ax[0].plot([0, 1], [0, 1], 'k--', lw=.8)
ax[0].set(xlabel='energia pedida', ylabel='energia servida', title='(a) Pedida frente a servida')
ax[1].hist(REAL.margen, bins=30, color='#888')
ax[1].set(xlabel='|servida - pedida|', ylabel='canciones', title='(b) Margen')
plt.tight_layout(); plt.show()"""))

A(md("""## 7b. Measured trace against simulated trace

This is the part that speaks to the circularity objection. For each `comparativa` session
the same subject, the same candidate pool and the same hybrid ranking are used twice; the
**only** thing that differs is whether the heart rate came from the sensor or from the
identified ODE driven by the real speed. So every difference in the list served is
attributable to the trace.

Three quantities, in increasing order of how much they matter:

1. **The trace error** (`RMSE`, `r2`): how well the ODE reproduces the recording at all.
2. **The energy error**: how far the requested energy moves when the trace is simulated.
   This is the controller's sensitivity to the plant model, and it is what a synthetic
   evaluation gets wrong at the controller's input.
3. **The overlap of the playlists** (Jaccard over served track ids, and the share of slots
   at which the same track is served). This is what the user would actually notice, and it
   is the figure to quote: if it is low, a result obtained on synthetic traces does not
   transfer to real ones.
"""))

A(code("""def comparar(sid):
    r = REC[REC.session_id == sid]
    a, b = r[r.source == 'real'], r[r.source == 'simulada']
    ta, tb = set(a.track_id), set(b.track_id)
    # por hueco: solo los minutos en que AMBAS sirvieron algo
    ja = a.set_index('minute').track_id
    jb = b.set_index('minute').track_id
    com = ja.index.intersection(jb.index)
    mismo = float((ja.loc[com] == jb.loc[com]).mean()) if len(com) else np.nan
    # energia pedida, emparejada por minuto
    ea = a.set_index('minute').energy_requested
    eb = b.set_index('minute').energy_requested
    ce = ea.index.intersection(eb.index)
    de = (ea.loc[ce] - eb.loc[ce]).abs() if len(ce) else pd.Series(dtype=float)
    inf = SIMINFO[sid]
    return dict(session_id=sid, sport=a.sport.iloc[0],
                tau_s=round(inf['tau'], 1), r2_libre=round(inf['r2_aqui'], 3),
                rmse_ppm=round(inf['rmse'], 1),
                n_real=len(a), n_sim=len(b),
                d_energia_media=round(float(de.mean()), 4) if len(de) else np.nan,
                d_energia_p90=round(float(np.percentile(de, 90)), 4) if len(de) else np.nan,
                jaccard=round(len(ta & tb) / max(len(ta | tb), 1), 3),
                mismo_hueco=round(mismo, 3) if mismo == mismo else np.nan)

CMPT = pd.DataFrame([comparar(s) for s in SEL.loc[SEL.panel == 'comparativa', 'session_id']])
display(CMPT)

print(f"mediana: r2 {CMPT.r2_libre.median():+.3f}  RMSE {CMPT.rmse_ppm.median():.1f} ppm  "
      f"|d energia| {CMPT.d_energia_media.median():.4f}")
print(f"solapamiento de listas: Jaccard mediano {CMPT.jaccard.median():.3f}  "
      f"| misma pista en el mismo hueco {CMPT.mismo_hueco.median():.3f}")
print()
print("Como leerlo: un Jaccard alto con un RMSE de varias decenas de ppm significa que el")
print("sistema es ROBUSTO al modelo de la planta, no que el modelo sea bueno. Un Jaccard")
print("bajo significa que una evaluacion hecha sobre trazas sintetizadas no se traslada.")"""))

A(code("""sids_c = SEL.loc[SEL.panel == 'comparativa', 'session_id'].tolist()
fig, ax = plt.subplots(2, 3, figsize=(14, 6))
for a, sid in zip(ax.ravel(), sids_c):
    sub = SEL[SEL.session_id == sid].iloc[0]
    hr, sim = SERIES[sid], SIM[sid]
    r = REC[REC.session_id == sid]
    a.plot(np.arange(len(hr)), hr, lw=1.3, label='FC medida')
    a.plot(np.arange(len(sim)), sim, lw=1.1, ls='--', label='FC simulada (EDO libre)')
    a2 = a.twinx()
    for src, ls in (('real', '-'), ('simulada', '--')):
        d = r[r.source == src]
        a2.step(d.minute, d.energy_requested, where='post', lw=1.0, ls=ls,
                color='#b35', alpha=.75, label=f'energia ({src})')
    a2.set_ylim(0, 1.05); a2.grid(False)
    a.set(title=f"{sid} - {sub.sport} (tau {SIMINFO[sid]['tau']:.0f} s, "
                f"r2 {SIMINFO[sid]['r2_aqui']:+.2f})", xlabel='minuto')
    a.legend(fontsize=6, loc='upper left'); a2.legend(fontsize=6, loc='lower right')
ax[0, 0].set_ylabel('ppm'); ax[1, 0].set_ylabel('ppm')
plt.tight_layout(); plt.show()"""))

A(md("""## 7c. What the definition of HR_rest costs

The reserve is `HR_max - HR_rest`, and it is the denominator of every %HRR the controller
sees, so the definition of `HR_rest` moves every zone boundary. Two definitions are
available and neither is a measurement of resting heart rate:

* **`fitrec`**: the dataset's own `hr_rest` field, which is **60 bpm for all 623 users**
  of `fitrec_run.json`. A default, so it individualises nothing.
* **`observada`**: the 10th percentile of the per-session minima of that user's own
  recordings, floored at 35 bpm. Individual, but it is the lowest heart rate seen **during
  exercise** — a warm-up or a pause at a traffic light — which makes it an **upper bound**
  on resting heart rate, not an estimate of it. Calling it `HR_rest` in the paper without
  saying so would be an overclaim.

The 10th percentile rather than the minimum, because one sensor dropout would otherwise
set the floor: 4 % of users have a session minimum below 45 bpm, which falls to 1 % with
the percentile.

This cell re-runs **only the controller**, not the recommender, under both definitions, so
the cost is seconds and the effect is isolated to the controller's input.
"""))

A(code("""def energias(hr, hr_rest, hr_max):
    ec = vc.EnergyCalculator({'HR_rest': hr_rest, 'HR_max': hr_max}, hr,
                             fuzzy_controller=FC)
    out = []
    while True:
        e = ec.calculate_energy()
        if e == -1:
            break
        out.append((ec.get_session_minute(), e))
        if ec.pass_song_duration(3) == -1:
            break
    return pd.DataFrame(out, columns=['minute', 'energy'])

filas_s = []
for _, sub in SEL.iterrows():
    hr = SERIES[sub.session_id]
    fila = meta.loc[meta.session_id == sub.session_id].iloc[0]
    r_obs, r_fit = fila.hr_rest_observada, fila.hr_rest_fitrec
    if not (np.isfinite(r_obs) and np.isfinite(r_fit)):
        continue
    a = energias(hr, r_fit, sub.hr_max_user)
    b = energias(hr, r_obs, sub.hr_max_user)
    j = a.merge(b, on='minute', suffixes=('_fitrec', '_obs'))
    if not len(j):
        continue
    filas_s.append(dict(
        session_id=sub.session_id, sport=sub.sport,
        hr_rest_fitrec=float(r_fit), hr_rest_obs=round(float(r_obs), 1),
        reserva_fitrec=float(sub.hr_max_user - r_fit),
        reserva_obs=round(float(sub.hr_max_user - r_obs), 1),
        d_reserva_pct=round(100 * ((sub.hr_max_user - r_obs) /
                                   (sub.hr_max_user - r_fit) - 1), 1),
        e_fitrec=round(float(j.energy_fitrec.mean()), 4),
        e_obs=round(float(j.energy_obs.mean()), 4),
        d_energia_media=round(float((j.energy_obs - j.energy_fitrec).mean()), 4),
        d_energia_max=round(float((j.energy_obs - j.energy_fitrec).abs().max()), 4)))

SENS = pd.DataFrame(filas_s)
display(SENS)
print(f"cambio de reserva: mediana {SENS.d_reserva_pct.median():+.1f} %  "
      f"(min {SENS.d_reserva_pct.min():+.1f} %, max {SENS.d_reserva_pct.max():+.1f} %)")
print(f"cambio de energia pedida: mediana {SENS.d_energia_media.median():+.4f}  "
      f"desviacion maxima en un hueco {SENS.d_energia_max.max():.4f}")
print()
print("Lo que esto significa para el articulo: el suelo observado es mas alto que 60 ppm")
print("en la mayoria de los usuarios, asi que la reserva se ENCOGE, todo %FCR SUBE y los")
print("cortes de la ACSM muerden antes. El controlador pide menos energia para la misma")
print("frecuencia cardiaca. No es un detalle de redaccion: mueve las cifras de 2b.")"""))

A(md("""\
## 8. Export

Two files. The CSV is the per-slot record. The JSON describes every composite subject:
its physiological parameters on one side, its listening history on the other, and the
fact that the two were paired arbitrarily.
"""))

A(code("""\
csv_path = os.path.join(DIR_OUT, 'real_trace_recommendations.csv')
REC.to_csv(csv_path, index=False)
print(f"escrito {csv_path}  ({len(REC)} filas)")

sujetos = []
for _, sub in SEL.iterrows():
    hr = SERIES[sub.session_id]
    ui = int(sub.user_index)
    h = hist[hist.user_id == sub.user_id]
    top = (h.groupby('artist').size().sort_values(ascending=False).head(10))
    d = REC[(REC.session_id == sub.session_id) & (REC.source == 'real')]
    dsim = REC[(REC.session_id == sub.session_id) & (REC.source == 'simulada')]
    sujetos.append({
        'subject_id': f"S{len(sujetos) + 1:02d}",
        'pairing': {
            'method': 'arbitrary; histories drawn at regular quantiles of the '
                      'history-length distribution so the twelve span it',
            'meaning': 'none: no person contributes both a heart-rate recording and a '
                       'listening history, so the two halves are unrelated',
        },
        'physiology': {
            'source': 'FitRec, real recording',
            'session_id': sub.session_id,
            'sport': sub.sport,
            'gender': (None if pd.isna(sub.gender) else str(sub.gender)),
            'duration_min': round(float(sub.dur_min), 2),
            'n_minutes_used': int(len(hr)),
            'hr_rest_bpm': float(sub.hr_rest_user),
            'hr_rest_note': 'a constant 60 bpm for all 623 users of fitrec_run.json '
                            '(one distinct value), so it is a dataset default and not a '
                            'measurement. The reserve below is therefore a per-person '
                            'NUMBER but not a per-person MEASUREMENT: only hr_max varies.',
            'hr_max_bpm': float(sub.hr_max_user),
            'hr_max_source': 'the per-user hr_max field of the processed FitRec release '
                             '(fitrec_run.json). It is NOT an age formula: 287 of its 623 '
                             'values are non-integer. Nor is it simply the peak observed '
                             'in that user sessions: across the 248 users for which both '
                             'are available the declared value exceeds the observed peak '
                             'by a median of 13.5 bpm, and in 23 % of users it falls '
                             'BELOW a heart rate the user actually reached, which no '
                             'maximum can. Its provenance is undocumented, so %HRR here '
                             'is individualised through a quantity of unclear origin.',
            'reserve_bpm': float(sub.reserva),
            'hr_mean_bpm': round(float(np.mean(hr)), 2),
            'hr_min_bpm': round(float(np.min(hr)), 2),
            'hr_peak_bpm': round(float(np.max(hr)), 2),
            'hrr_mean': round(float((np.mean(hr) - sub.hr_rest_user) / sub.reserva), 4),
            'intensity_stratum': str(sub.banda),
            'tau_s_identified': (None if pd.isna(sub.tau_s) else round(float(sub.tau_s), 1)),
            'tau_note': 'identified by ARX for context only; NOT used to generate '
                        'anything here, as these traces are measured. null means this '
                        'session has no speed channel, so there is no exogenous input '
                        'with which to identify tau at all: only 963 of 6,232 FitRec '
                        'sessions carry speed, and 940 of those converged. It is not '
                        'filled in from the per-sport distribution, because sport '
                        'explains only 15 % of the variance of log tau',
        },
        'music': {
            'source': 'Million Song Dataset (Kaggle), real listening history',
            'user_id': str(sub.user_id),
            'user_index': ui,
            'n_interactions': int(len(h)),
            'history_length_note': 'the histories span the quantiles of the '
                                   'history-length distribution; see notebook 10 s4',
            'n_distinct_tracks': int(h.track_id.nunique()),
            'n_distinct_artists': int(h.artist.nunique()),
            'mean_track_energy': round(float(h.energy.mean()), 4),
            'top_artists': [{'artist': a, 'plays': int(n)} for a, n in top.items()],
            'cluster_profile': {str(c): round(float(p), 4)
                                for c, p in enumerate(PROF[ui]) if p > 0},
        },
        'panel': str(sub.panel),
        'recommendations': {
            'from': 'the measured trace',
            'n_songs': int(len(d)),
            'n_distinct_artists': int(d.artist.nunique()),
            'mean_energy_requested': round(float(d.energy_requested.mean()), 4),
            'mean_energy_served': round(float(d.energy_served.mean()), 4),
            'mean_margin': round(float(d.margen.mean()), 4),
            'max_margin': round(float(d.margen.max()), 4),
        },
    })
    if sub.panel == 'comparativa':
        inf = SIMINFO[sub.session_id]
        row = CMPT[CMPT.session_id == sub.session_id].iloc[0]
        sujetos[-1]['simulated_counterpart'] = {
            'why': 'the same subject, pool and ranking are run a second time on a trace '
                   'produced by the identified ODE instead of the sensor, so any '
                   'difference in the list served is attributable to the trace alone',
            'model': 'HR[i+1] = a*HR[i] + (1-a)*K*u[i] + c, free simulation, dt = 10 s, '
                     'driven by the real speed and never by the measured heart rate',
            'tau_s': round(inf['tau'], 1), 'a': round(inf['a'], 6),
            'K': round(inf['k'], 4), 'c': round(inf['c'], 4),
            'r2_free_run': round(inf['r2_aqui'], 4),
            'r2_free_run_published': round(inf['r2_publicado'], 4),
            'rmse_bpm': round(inf['rmse'], 2),
            'n_songs': int(len(dsim)),
            'mean_abs_energy_difference': (None if row.d_energia_media != row.d_energia_media
                                           else float(row.d_energia_media)),
            'playlist_jaccard': float(row.jaccard),
            'same_track_same_slot': (None if row.mismo_hueco != row.mismo_hueco
                                     else float(row.mismo_hueco)),
        }

payload = {
    'description': 'Composite subjects: real FitRec heart-rate recordings paired with '
                   'real Million Song Dataset listening histories. The pairing is '
                   'arbitrary; no subject provides both.',
    'panels': {
        'demo': 'selected on heart rate alone, which is all the controller sees; these '
                'are the demonstration that the system turns a real recording into a '
                'concrete sequence of tracks',
        'comparativa': 'selected among the sessions that have an identified tau, so the '
                       'measured trace can be set against the ODE-simulated one and the '
                       'two resulting playlists compared',
    },
    'why_tau_is_usually_absent': 'identifying tau needs an exogenous input u. The only '
                                 'one FitRec carries is speed, present in 963 of 6,232 '
                                 'sessions, of which 940 converged; no session without '
                                 'speed has a tau. FitRec has no power or cadence '
                                 'channel at all.',
    'open_loop': 'The system reads the heart-rate trace and does not alter it. No effect '
                 'of music on heart rate is assumed or claimed.',
    'operating_point': {
        'als_factors': FACTORS, 'als_regularization': REG,
        'als_confidence_alpha': ALPHA_CONF,
        'rerank_alpha': ALPHA,
        'rerank_alpha_note': 'chosen under a declared budget of 5 % of MAP@20, not by '
                             'maximising validation MAP; see v2_helpers for the caveat',
        'bm25': {'K1': v2.BM25_K1, 'B': v2.BM25_B},
        'pool_size': POOL_SIZE, 'min_per_band': MIN_PER_BAND,
        'random_state': RANDOM_STATE,
    },
    'controller': {
        'zones': 'ACSM, in %HRR', 'slope_window_min': vc.WINDOW_MIN,
        'slope_boundaries_reserve_per_min': {'A': vc.A_SLOPE, 'B': vc.B_SLOPE},
        'boundaries_source': '60th and 90th percentiles of the absolute 3-minute slope '
                             'over 304,237 real FitRec minutes',
        'rule_base': 'unchanged from the original system',
    },
    'subjects': sujetos,
}
json_path = os.path.join(DIR_OUT, 'real_trace_subjects.json')
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)
print(f"escrito {json_path}  ({len(sujetos)} sujetos)")
print(json.dumps(payload['subjects'][0], ensure_ascii=False, indent=2)[:1400])"""))

A(md("""\
## What this does and does not show

It shows that the complete system, at the operating point the manuscript reports, turns a
**real** heart-rate recording into a concrete sequence of tracks, and it makes the whole
chain inspectable: the measured heart rate, the %HRR it implies, the slope, the energy the
controller requests, and the track actually served with its own energy.

It does not show that the music changes what the person does. The actuator's authority
over heart rate is not established in the literature and is not assumed anywhere here.

The comparison panel does not validate the ODE generator either. It measures one specific
thing: how much the **recommendation** moves when the trace is simulated rather than
measured. A high overlap means the recommender is insensitive to the plant model at this
operating point, which is a statement about the recommender's robustness, not evidence
that the simulated traces are physiologically faithful.

Three limitations that belong in the manuscript alongside this material:

1. **The subjects are composites.** The pairing of a physiological recording with a
   listening history is arbitrary, and the JSON says so for each subject.
2. **HR_rest is a dataset default**, 60 bpm for every FitRec user, so the reserve is
   individualised only through HR_max. %HRR is still preferable to %HRmax because the
   offset it corrects is real, but it must not be described as a measured per-subject
   reserve.
3. **The listening histories are thin.** The filter that builds the interaction matrix
   only requires more than five plays, so most users contribute a handful. A cluster
   preference profile estimated from eight plays over two artists carries very little
   information, which is a large part of why the re-ranking weight `alpha` buys so little
   MAP and why maximising validation MAP drives it to zero. The per-subject history size
   is in the exported JSON; read the results against it.
4. **The comparison panel is favourably selected.** Within each sport it takes the
   session the ODE reproduces *best*, because a comparison run on a trace the model
   cannot reproduce at all would say nothing about the generator and everything about a
   bad fit. So the playlist overlap it reports is an **upper bound**: across the 940
   identified sessions the median free-run r2 is 0.49 and 31 % fall below 0.3.
5. **The policy has no notion of the session's purpose.** The neutral band of the rule
   base spans *Moderate* to *Vigorous*, so a deliberately easy session still receives
   mid-to-high energy music. `2b.Intensity control experiment.ipynb` quantifies that, and
   it is a property of the rule base, not of this demonstration.
"""))

nb = {"cells": CELLS,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}

with io.open(DST, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
print(f"escrito {DST}  ({len(CELLS)} celdas)")
