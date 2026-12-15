"""Symmetric accounting decomposition. No selection or fitting."""

import itertools
from pathlib import Path
import pandas as pd
import numpy as np

src = Path("a3/results")
rows = []
for key in "E1 E2 E7 B2 S3 S4".split():
    parts = []
    for phase in ("history", "evaluation"):
        r = pd.read_csv(src / f"{phase}_metrics.csv", index_col=0).loc[key + "_normal"]
        parts.append(
            np.array([r.orders * 30 / r.days, r["fill"], np.log1p(r.r12) * 10000 / r.n])
        )
    old, new = parts
    effect = np.zeros(3)
    for perm in itertools.permutations(range(3)):
        v = old.copy()
        for i in perm:
            before = v.prod()
            v[i] = new[i]
            effect[i] += (v.prod() - before) / 6
    assert np.isclose(effect.sum(), new.prod() - old.prod())
    rows.append([key, old.prod(), new.prod(), *effect])
pd.DataFrame(
    rows, columns="expert old new order_rate fill_rate log_return_per_fill".split()
).to_csv(Path(__file__).parent / "results/transfer.csv", index=False)
d = pd.read_csv(src / "evaluation_orders.csv.gz")


def fills(model):
    t = d[(d.model == model) & (d.j >= 0)]
    return set(
        t[["key", "s", "j", "end", "p", "sell"]].itertuples(index=False, name=None)
    )


assert fills("F2_normal") == fills("F2fixed_normal")
