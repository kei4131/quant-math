import pandas as pd
import numpy as np
from zones import measure, label
from scipy.special import expit
from discovery import recall
import json


def prepare(d, a):
    f = measure(d)
    cfg = json.load(open("../quant-math/results/logit.json"))[a]
    X = f[cfg["features"]].to_numpy(float)
    f["prob"] = expit(X @ np.array(cfg["coef"][0]) + cfg["intercept"][0])
    f["zone"] = f[["fast1", "slow1", "node1"]].any(axis=1)
    f["res"] = f[["fast-1", "slow-1", "node-1"]].any(axis=1)
    f["usable"] = f.valid & label(d, 27).notna()
    tr = f.usable & (d.t.shift(-27) < "2024") & f.zone
    te = f.usable & (d.t >= "2024") & f.zone
    f["memory"] = 0.0
    f.loc[te, "memory"] = recall(X, (label(d) > 0).astype(int).to_numpy(), tr, te)
    c, l, h, v = d.c, d.l, d.h, d.v
    atr = f.atr
    lo = l.shift().rolling(72).min()
    hi = h.shift().rolling(72).max()
    pivot = l.shift(3).where(l.shift(3) == l.rolling(7).min()).ffill().shift()
    # Prior resistance, frozen at the first close above a rolling high.
    flip = hi.where(c > hi).ffill(limit=72).shift()
    w = atr.shift() * (0.35 + 0.15 * f.risk.shift().clip(-1, 1))

    def hit(level, width=w):
        return (c.shift() > level + width) & (l <= level + width)

    levels = dict(
        pivot=pivot,
        flip=flip,
        vwap=(v * c).rolling(72).sum().shift() / v.rolling(72).sum().shift(),
        dense=c.rolling(48).median().shift(),
        low24=l.rolling(24).min().shift(),
        low96=l.rolling(96).min().shift(),
        dynamic=l.rolling(48).min().shift(),
    )
    for key, val in levels.items():
        f[key] = hit(val)
    tests = sum((abs(l.shift(i) - pivot) < w).astype(int) for i in range(1, 49))
    f["fresh"] = f["pivot"] & (tests <= 2)
    f["repeat"] = f["pivot"] & (tests > 2)
    f["confluence"] = f[["fast1", "slow1", "node1", *levels]].sum(axis=1) >= 2
    f["depth"] = (hi - c) / atr
    f["width"] = (hi - lo) / atr
    f["accel"] = (c - 2 * c.shift(24) + c.shift(48)) / atr
    f["breakout"] = (c > hi).rolling(24).max() > 0
    f["duration"] = (f.trend > 2).rolling(48).sum()
    f["failed"] = c < c.rolling(48).mean()
    f["lagfactor"] = f.pos - f.m24
    for k in [6, 12, 24, 36, 48, 72]:
        f["lag" + str(k)] = (c.shift(k) - c.rolling(2 * k).mean()) / atr
    f["ret12"] = label(d)
    return pd.concat([d, f], axis=1)
