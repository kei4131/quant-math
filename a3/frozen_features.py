"""Rebuild A1 features and immutable A2 distance scales without any evaluation data."""

import json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from structure import prepare
from value import features

path = Path("../quant-math/a3/scales.json")
old = "body wick m6 m24 trend vol risk span pos fast1 slow1 node1".split()


def extend(asset, new=None):
    h = pd.read_pickle("cache/" + asset + ".pkl")[list("tohlcv")]
    assert h.t.max() == pd.Timestamp("2025-12-31 23:00")
    if new is not None:
        h = pd.concat([h, new], ignore_index=True)
    return prepare(h, asset)


def valid(d):
    return d.zone & d.valid & (d.t.diff(245) == pd.Timedelta(hours=245))


def lock():
    d = extend("SOL")
    train = (
        valid(d)
        & d.usable
        & (d.t.shift(-30) < "2024")
        & (d.t.shift(-30) - d.t == pd.Timedelta(hours=30))
    )
    prior = d.usable & d.zone & (d.t.shift(-27) < "2024")
    weights = json.load(open("../quant-math/a2/results/SOL.json"))["tail_importance"]
    obj = {}
    for key, cols, rows in [("safe", features, train), ("decay", old, prior)]:
        model = StandardScaler().fit(d.loc[rows, cols].to_numpy(float))
        obj[key] = dict(
            features=cols,
            mean=model.mean_.tolist(),
            scale=model.scale_.tolist(),
            weights=weights if key == "safe" else [],
            n=int(rows.sum()),
        )
    path.write_text(json.dumps(obj, indent=2))


if __name__ == "__main__":
    lock()
