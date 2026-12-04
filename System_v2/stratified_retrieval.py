"""
Recuperacion estratificada por energia.

Problema que resuelve
---------------------
`recommend_song(energy, energy_margin=0.05)` recorre los candidatos devueltos por ALS
buscando uno cuya energia caiga en +-0.05 del objetivo. Si la lista no cubre todo el eje
de energia, no encuentra nada y el sistema se queda mudo sin avisar.

El catalogo esta fuertemente sesgado hacia energia alta:

    energy 0.0-0.1:  1.063 temas ( 2,10 %)
    energy 0.4-0.5:  4.048 temas ( 7,99 %)
    energy 0.9-1.0: 13.206 temas (26,06 %)

y el consecuente `Low` del controlador difuso defuzzifica a 0.044, justo donde menos hay.
Medido sobre el historial reducido (247 usuarios, 3.144 temas) con ALS:

    objetivo    top-100 actual    estratificado
       0.044            18,6 %            0,0 %
       0.150            10,5 %            0,0 %
       0.300             0,8 %            0,0 %
       >= 0.50            0,0 %            0,0 %

Coste: la posicion media del candidato elegido pasa de 49,6 a 94,6 (mismo presupuesto de
100 candidatos). Sobre 3.144 temas sigue siendo el 3 % superior del ranking.

Uso
---
Sustituye `make_recommendations` y `recommend_song` en `ALSRecommender` (cuadernos 8 y 9).
La reponderacion por cluster de `HybridRecommender` no cambia: opera sobre el conjunto de
candidatos, y ese conjunto sigue estando ordenado por puntuacion dentro de cada banda.
"""

import numpy as np


def make_recommendations_stratified(self, user_index, n=100, n_bands=10, pool_factor=20):
    """Top-M por banda de energia en vez de top-N global.

    Pide a ALS un pozo mucho mayor (`n * pool_factor`) y se queda con los mejores de cada
    banda. Dentro de cada banda se respeta el orden de ALS, asi que la personalizacion no
    se pierde: lo unico que cambia es que se garantiza cobertura de todo el eje.
    """
    self.user_index = user_index
    user_items = self.interaction_matrix.tocsr()[user_index]

    n_items = self.interaction_matrix.shape[1]
    pool = int(min(n * pool_factor, n_items))
    idx, scores = self.als_model.recommend(
        user_index, user_items, N=pool, filter_already_liked_items=True)

    track_ids = np.asarray(self.track_uniques)[idx]
    energies = (self.df_music_info.set_index('track_id')
                .loc[track_ids, 'energy'].to_numpy(dtype=float))

    # ALS ya devuelve ordenado por puntuacion descendente
    bands = np.clip((energies * n_bands).astype(int), 0, n_bands - 1)
    por_banda = max(1, n // n_bands)

    keep = []
    for b in range(n_bands):
        loc = np.where(bands == b)[0]
        keep.extend(loc[:por_banda].tolist())

    # si alguna banda esta vacia, se completa con los mejores que queden
    if len(keep) < n:
        ya = set(keep)
        keep.extend([i for i in range(len(idx)) if i not in ya][:n - len(keep)])

    keep = sorted(set(keep))
    self.recommendations = [(track_ids[i], float(energies[i]), float(scores[i]), False)
                            for i in keep]
    return self.recommendations


def recommend_song_with_fallback(self, energy, energy_margin=0.05, max_margin=0.30):
    """Como el original, pero ensancha el margen en vez de devolver None en silencio.

    Devuelve (track_id, energia) y, ademas, deja en `self.last_margin` el margen que hizo
    falta. Si acaba siendo mayor que `energy_margin` de forma habitual, es senal de que la
    lista de candidatos no cubre bien el eje.
    """
    if self.recommendations is None:
        raise ValueError("No recommendations available. Please call make_recommendations first.")

    margen = energy_margin
    while margen <= max_margin:
        mejor, mejor_d = None, float('inf')
        for i, (track_id, track_energy, score, usada) in enumerate(self.recommendations):
            if usada:
                continue
            d = abs(track_energy - energy)
            if d <= margen and d < mejor_d:
                mejor, mejor_d = i, d
        if mejor is not None:
            track_id, track_energy, score, _ = self.recommendations[mejor]
            self.recommendations[mejor] = (track_id, track_energy, score, True)
            self.last_margin = margen
            return track_id, track_energy
        margen *= 2

    # agotado: se devuelve el mas cercano sin marcar, para no quedarse mudo
    libres = [(abs(e - energy), i) for i, (_, e, _, u) in enumerate(self.recommendations) if not u]
    if not libres:
        self.last_margin = None
        return None, None
    _, i = min(libres)
    track_id, track_energy, score, _ = self.recommendations[i]
    self.recommendations[i] = (track_id, track_energy, score, True)
    self.last_margin = float('inf')
    return track_id, track_energy


def cobertura_energia(recommendations, n_bands=10):
    """Diagnostico: cuantas bandas de energia cubre una lista de candidatos."""
    e = np.array([r[1] for r in recommendations], dtype=float)
    b = np.clip((e * n_bands).astype(int), 0, n_bands - 1)
    return len(np.unique(b)), n_bands
