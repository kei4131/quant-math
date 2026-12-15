import numpy as np
import pandas as pd


def measure(d):
    o, h, l, c, v = [d[k] for k in "ohlcv"]
    prev = c.shift()
    atr = (np.maximum(h, prev) - np.minimum(l, prev)).rolling(24).mean()
    scale = atr.replace(0, np.nan)
    f = pd.DataFrame(
        dict(
            body=(c - o) / scale,
            wick=(c - l - h + c) / scale,
            m6=(c - c.shift(6)) / scale,
            m24=(c - c.shift(24)) / scale,
            trend=(c - c.shift(168)) / scale,
            vol=v / v.rolling(48).mean() - 1,
            risk=scale / scale.rolling(96).mean() - 1,
            span=(h - l) / scale - 1,
            pos=(c - c.rolling(48).mean()) / scale,
        )
    ).clip(-10, 10)
    f["atr"] = atr
    # Highest-volume prior candle's typical price, a concentration proxy.
    idx = v.shift().rolling(72).apply(np.argmax, raw=True)
    node = ((h + l + c) / 3).to_numpy()[
        np.maximum(0, np.arange(len(d)) - 72 + idx.fillna(0).astype(int))
    ]
    width = 0.35 * atr.shift()
    valid = (d.t.diff(169) == pd.Timedelta(hours=169)) & (atr > 0)
    for side, bar in [(1, l), (-1, h)]:
        for key, level in [
            (
                "fast",
                (
                    bar.shift().rolling(48).min()
                    if side == 1
                    else bar.shift().rolling(48).max()
                ),
            ),
            (
                "slow",
                (
                    bar.shift().rolling(168).min()
                    if side == 1
                    else bar.shift().rolling(168).max()
                ),
            ),
            ("node", node),
        ]:
            f[key + str(side)] = (
                valid
                & ((prev - level) * side > width)
                & ((bar - level) * side <= width)
            )
    f["valid"] = valid
    return f


def label(d, period=12):
    return (d.c.shift(-period) / d.o.shift(-1) - 1).where(
        d.t.shift(-period) - d.t == pd.Timedelta(hours=period)
    )
