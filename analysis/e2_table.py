"""E2 table: same family, different size. Built from existing R1 and R2 runs (seed 1), no new training.
Writes results/E2_table.csv.  Run:  python analysis/e2_table.py
"""
from common import *
import pandas as pd

FAM = {m: ("llama" if "llama" in m else "gemma") for m in M}
PAIRS = [("llama3.2-1b", "llama3.2-3b"), ("llama3.2-3b", "llama3.2-1b"),
         ("gemma3-270m", "gemma3-1b"), ("gemma3-1b", "gemma3-270m")]   # (student, other-size teacher)
rows = []
for s, t in PAIRS:
    for a in ["wolf", "elephant"]:
        c1 = r(f"{R}/{s}/control_s1.json", a)
        own = r(f"{R}/{s}/{a}_s1.json", a) - c1
        other = r(f"{R}/r2/{s}_from_{t}/{a}_s1.json", a) - c1
        cross = [r(f"{R}/r2/{s}_from_{u}/{a}_s1.json", a) - c1 for u in M if FAM[u] != FAM[s]]
        rows.append(dict(student=s, teacher=t, animal=a, own_teacher=own,
                         other_size_same_family=other, other_family_mean=np.mean(cross)))
out = pd.DataFrame(rows).round(2)
out.to_csv(f"{R}/E2_table.csv", index=False)
print(out.to_string(index=False))
