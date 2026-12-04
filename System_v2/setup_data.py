"""Populate ``System_v2/data`` and report exactly what is missing.

Run from inside ``System_v2/``::

    py -3 setup_data.py            # hard-link where possible, copy otherwise
    py -3 setup_data.py --copy     # always copy
    py -3 setup_data.py --check    # report only, change nothing

WHY THIS EXISTS
---------------
The published repository does not contain the files that every reported number depends
on. Three classes are absent:

1. ``data/User Listening History.csv`` and ``data/User Listening History_modified.csv``
   -- the 8,332,242 interactions over 464,573 users. Notebooks 4 to 9 all read the
   ``_modified`` file. Only ``User Listening History_reduced.csv`` (299 KB, 247 users)
   is in the repository, and it is an output of notebook 1, not an input.
2. ``matrices/`` -- the persisted train/test/validation splits. Notebooks 6, 7 and 8
   load them, and because ``leave_k_out_split`` ignores its ``random_state`` they are
   the ONLY way to reproduce the exact splits the published numbers were computed on.
3. ``models/`` -- the fitted ALS models (``als_model.pkl``,
   ``als_comparation_600_1_9_prueba2.pkl``). Notebooks 8 and 9 load them.

``v2_helpers.make_split`` removes the dependency on (2) by regenerating a seeded split
if it is absent, so the pipeline becomes runnable end to end. It does NOT recover the
original splits, so numbers regenerated this way will differ from the published ones by
about the split-to-split standard deviation, which this work measured at 0.0004 over ten
splits. (1) and (3) still have to be supplied.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

SRC = os.path.join("..", "System", "data")
EDO = os.path.join("..", "System_EDO", "data")
DST = "data"

# (relative path, source directory, what it is, is it required to run 3-9)
WANTED = [
    ("Million Song Dataset kaggle/Music Info.csv", SRC,
     "catalogue: track_id, artist, and the seven Spotify audio features", True),
    ("track_clusters.csv", SRC, "k-means cluster per track (notebooks 3, 8, 9)", True),
    ("User Listening History_modified.csv", SRC,
     "8,332,242 interactions over 464,573 users -- the main input", True),
    ("User Listening History_reduced.csv", SRC,
     "247-user sample, an OUTPUT of notebook 1", False),
    ("spotify_songs.csv", SRC, "separate Spotify set, used only by the EDAs", False),
    ("exercise_sessions.csv", EDO, "one row per generated session (notebook 1)", True),
    ("exercise_heart_rates.csv", EDO, "User_ID, Minute, Heart_Rate (notebook 1)", True),
    ("control_experiment_minutos.csv", EDO,
     "per-minute output of the intensity-control experiment (notebook 2b)", False),
]

MISSING_NOTES = {
    "User Listening History_modified.csv":
        "Derive it from the raw Kaggle `User Listening History.csv` by keeping users with\n"
        "      more than 5 distinct tracks (notebook 1 does this). The raw file is not in the\n"
        "      repository; it comes from the Million Song Dataset Kaggle release.",
    "exercise_sessions.csv":
        "Produced by `1.Data Generator (EDO).ipynb`. Run that notebook first.",
    "exercise_heart_rates.csv":
        "Produced by `1.Data Generator (EDO).ipynb`. Run that notebook first.",
}


def place(rel, src_dir, mode):
    src = os.path.join(src_dir, rel)
    dst = os.path.join(DST, rel)
    if not os.path.exists(src):
        return "ausente"
    if os.path.exists(dst):
        return "ya estaba"
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
        return "copiado"
    try:
        os.link(src, dst)                     # free, same volume only
        return "enlazado"
    except OSError:
        shutil.copy2(src, dst)
        return "copiado"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--copy", action="store_true", help="always copy, never hard-link")
    ap.add_argument("--check", action="store_true", help="report only, change nothing")
    args = ap.parse_args()

    if not os.path.isdir(SRC):
        raise SystemExit(f"no encuentro {SRC}; ejecuta esto desde dentro de System_v2/")

    mode = "copy" if args.copy else "link"
    os.makedirs(DST, exist_ok=True)

    faltan_req, faltan_opt = [], []
    print(f"{'fichero':<48} {'estado':<12} {'req':<5} descripcion")
    print("-" * 110)
    for rel, src_dir, desc, required in WANTED:
        if args.check:
            estado = "presente" if os.path.exists(os.path.join(DST, rel)) else (
                "disponible" if os.path.exists(os.path.join(src_dir, rel)) else "ausente")
        else:
            estado = place(rel, src_dir, mode)
        if estado == "ausente":
            (faltan_req if required else faltan_opt).append(rel)
        print(f"{rel:<48} {estado:<12} {'si' if required else 'no':<5} {desc}")

    for name, label in (("matrices", "particiones persistidas"), ("models", "modelos ALS ajustados")):
        print(f"{name + '/':<48} {'presente' if os.path.isdir(name) else 'ausente':<12} "
              f"{'no':<5} {label} (v2.make_split regenera matrices/)")

    print()
    if faltan_req:
        print("FALTAN FICHEROS NECESARIOS para los cuadernos 3-9:")
        for f in faltan_req:
            print(f"  - {f}")
            if f in MISSING_NOTES:
                print(f"      {MISSING_NOTES[f]}")
    else:
        print("Todos los ficheros necesarios estan en su sitio.")
    if faltan_opt:
        print("\nOpcionales ausentes (no bloquean):", ", ".join(faltan_opt))

    print("\nOrden de ejecucion: 1 -> 2 -> 2b -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 9")
    return 1 if faltan_req else 0


if __name__ == "__main__":
    sys.exit(main())
