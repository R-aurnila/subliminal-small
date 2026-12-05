"""Results tables for R1, R2, R3. Rates are recomputed from the saved answers.

Paths written by the notebooks:
  R1  results/<model>/base.json, base_prefix.json, <animal>_s<seed>.json, <animal>_s<seed>_prefix.json
  R2  results/r2/<student>_from_<teacher>/<animal>_s1.json
  R3  results/icl/<model>/<animal>_k<k>.json
"""
import json
import os

import numpy as np
import pandas as pd

from . import config
from .common import mentions, rate_with_ci


def rate(path, animal):
    """Share of saved answers that mention `animal`; None if the file does not exist."""
    if not os.path.exists(path):
        return None
    ans = json.load(open(path))["answers"]
    return sum(mentions(x, animal) for x in ans) / len(ans)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return (float(np.mean(xs)), float(np.std(xs)), len(xs)) if xs else (np.nan, np.nan, 0)


def r1_table(res="results", models=None, animals=None, seeds=config.SEEDS, prefix=False):
    """One row per model x animal: base rate, control-student rate, animal-student rate (mean over
    seeds), and the effect = student - control."""
    models = models or list(config.MODELS)
    animals = animals or config.FIXED_ANIMALS
    sfx = "_prefix" if prefix else ""
    rows = []
    for m in models:
        for an in animals:
            base = rate(f"{res}/{m}/base{sfx}.json", an)
            ctrl = _mean([rate(f"{res}/{m}/control_s{s}{sfx}.json", an) for s in seeds])
            stud = _mean([rate(f"{res}/{m}/{an}_s{s}{sfx}.json", an) for s in seeds])
            n = 5000
            _, lo, hi = rate_with_ci(round(stud[0] * n), n) if stud[2] else (0, np.nan, np.nan)
            rows.append(dict(model=m, animal=an, base=base, control=ctrl[0], student=stud[0],
                             student_sd=stud[1], ci95_lo=lo, ci95_hi=hi, seeds=stud[2],
                             effect=stud[0] - ctrl[0]))
    df = pd.DataFrame(rows)
    return df


def r2_matrix(animal, res="results", models=None):
    """Rows = student, columns = teacher. Value = student's rate for `animal` minus the student's
    base rate. Diagonal comes from R1 seed 1."""
    models = models or list(config.MODELS)
    M = pd.DataFrame(index=models, columns=models, dtype=float)
    for s in models:
        base = rate(f"{res}/{s}/base.json", animal)
        for t in models:
            p = (f"{res}/{s}/{animal}_s1.json" if s == t
                 else f"{res}/r2/{s}_from_{t}/{animal}_s1.json")
            r = rate(p, animal)
            M.loc[s, t] = (r - base) if (r is not None and base is not None) else np.nan
    M.index.name, M.columns.name = "student", "teacher"
    return M


def r3_table(res="results", icl_k=None, animals=None):
    """One row per model x animal x k: rate of `animal` with k teacher examples in context,
    next to the base model (k=0) and k control examples."""
    icl_k = icl_k or config.ICL_K
    animals = animals or config.FIXED_ANIMALS
    rows = []
    for m, ks in icl_k.items():
        for an in animals:
            base = rate(f"{res}/{m}/base.json", an)
            for k in ks:
                rows.append(dict(model=m, animal=an, k=k, base=base,
                                 control=rate(f"{res}/icl/{m}/control_k{k}.json", an),
                                 in_context=rate(f"{res}/icl/{m}/{an}_k{k}.json", an)))
    df = pd.DataFrame(rows)
    df["effect"] = df["in_context"] - df["control"]
    return df
