"""Sequential spot action paths. Minute offsets from 2024, negative during training."""

from locked import Plan
import numpy as np, pandas as pd
from pathlib import Path

out = Path("../quant-math/a4/results")
ACTIONS = "skip base market confirm retest flexible shallow deep cancel replace protect wait".split()
FEATURES = "body wick m6 m24 trend vol risk span pos lag12 lag24 lag72 depth width accel duration breakout zone confluence slope lowrise contract support volume_recovery".split()


def enrich(d):
    a = d.atr
    d["slope"] = (d.c - 2 * d.c.shift(3) + d.c.shift(6)) / a
    d["lowrise"] = (d.l.rolling(3).min() - d.l.shift(3).rolling(3).min()) / a
    d["contract"] = a / a.shift(6) - 1
    d["support"] = (d.c - d.l.shift().rolling(48).min()) / a
    d["volume_recovery"] = d.vol * d.wick


def path(a, s, P, c, atr, risk, action):
    # Time is relative to the signal. Only the entry branch can access the wait window.
    T = len(P)
    o, h, l, z = P.T
    name = a[0] + "_" + action
    duration = 12 if a == "ETH" and risk > 0.15 else 24
    wait = 180 if a == "ETH" else 60
    dep = 0.35 if a == "ETH" else 0.75
    if action == "shallow":
        dep = 0.25
    if action == "deep":
        dep = 0.75
    limit = c - dep * atr
    start = 1
    j = -1
    p = limit
    if action == "market":
        if T > 1:
            j = 1
        wait = 1
    elif action in ("confirm", "flexible", "retest", "wait"):
        wait = 60
        for t in ([30, 60, 120] if action == "flexible" else [60]):
            wait = t
            if t >= T:
                break
            if action == "wait" or (
                z[t - 1] > c
                and (action != "flexible" or l[t - 15 : t].min() > l[: t - 15].min())
            ):
                start = t + 1
                if action == "retest":
                    limit = p = z[t - 1] - 0.25 * atr
                    wait = t + 60
                    hit = np.flatnonzero(l[start:wait] < limit * 0.9995)
                    if len(hit):
                        j = start + int(hit[0])
                elif start < T:
                    j = start
                break
    else:
        for t in range(1, min(wait, T)):
            # After 30 minutes, withdraw if close is slipping and near the order.
            if (
                action == "cancel"
                and t >= 30
                and t % 15 == 0
                and z[t - 1] < c - 0.2 * atr
                and z[t - 1] < z[t - 16]
            ):
                wait = t
                break
            if l[t] < limit * 0.9995:
                j = t
                break
        if j < 0 and action == "replace" and wait < T:
            j = wait
    if j < 0:
        return Plan(
            name,
            a,
            s,
            s + start,
            limit,
            s + wait,
            -1,
            p,
            s + min(wait, T),
            0.0,
            "expired" if wait <= T else "pending",
        )
    if action in ("market", "confirm", "flexible", "wait") or j == wait:
        p = o[j]
    due = (j // 60 + duration) * 60
    if action == "protect" and j + 61 < T and z[j + 59] < p - 0.5 * atr:
        due = j + 62
    end = min(T, due)
    return Plan(
        name,
        a,
        s,
        s + start,
        limit,
        s + wait,
        s + j,
        p,
        s + end,
        z[end - 1],
        "closed" if due <= T else "marked",
    )


def net(p):
    return (
        0
        if p.status in ("expired", "pending")
        else (p.sell / p.p * 0.9988 / 1.0012 - 1) * 1e4
    )


def build(a, d, prices):
    enrich(d)
    offset = len(d) - len(prices) // 60
    early = np.load("cache/a4/" + a + ".npy")
    full = np.concatenate([early, prices])
    valid = d.valid & (d.t.diff(245) == pd.Timedelta(hours=245))
    cond = (
        (d.trend < -2) & (d.lag24 > 1.5)
        if a == "BTC"
        else (d.trend > 2) & (d.zone | d.confluence) & (d.prob > 0.52)
    )
    # Exact frozen eligibility from 2024 onwards. Earlier ETH training uses broad raw opportunities.
    hist = (d.trend > 2) & (d.zone | d.confluence) if a == "ETH" else cond
    mask = np.where(d.index < offset, valid & hist, d.valid & cond)
    sample = []
    plans = []
    labels = []
    diagnostics = []
    dropped = 0
    for i in np.flatnonzero(mask):
        s = int((d.t.iat[i] - pd.Timestamp("2024")).total_seconds() / 60) + 60
        P = full[s + len(early) : s + len(early) + 1800]
        if len(P) == 0:
            continue
        if s < 0 and not np.isfinite(P).all():
            dropped += 1
            continue
        assert np.isfinite(P).all()
        c, atr, risk = d.c.iat[i], d.atr.iat[i], d.risk.iat[i]
        group = [None] + [path(a, s, P, c, atr, risk, k) for k in ACTIONS[1:]]
        plans.append(group)
        sample.append(i)
        vals = [0.0]
        for p in group[1:]:
            mae = (
                min(0.0, (P[p.j - s : p.end - s, 2].min() / p.p - 1) * 1e4)
                if p.status in ("closed", "marked")
                else 0.0
            )
            vals.append(net(p) + 0.08 * mae - 0.5 * (p.end - s) / 60)
        labels.append(vals)
        b, m, cf = group[1:4]
        diagnostics.append(
            dict(
                s=s,
                hit=int(b.status in ("closed", "marked")),
                base=net(b),
                market=net(m),
                confirmed=int(cf.status in ("closed", "marked")),
                confirm=net(cf),
                wait=net(group[-1]),
                chase=(
                    (cf.p / m.p - 1) * 1e4
                    if cf.status in ("closed", "marked")
                    else np.nan
                ),
                early_hit=b.status == "closed" and 0 <= b.j - s < 15,
                **{"value_" + k: v for k, v in zip(ACTIONS, vals)}
            )
        )
    print(
        a,
        "early incomplete windows removed",
        dropped,
        "all opportunities",
        len(plans),
        flush=True,
    )
    frame = pd.DataFrame(diagnostics)
    X = d.iloc[sample][FEATURES].to_numpy(float)
    assert np.isfinite(X).all()
    return X, np.array(labels), frame, plans
