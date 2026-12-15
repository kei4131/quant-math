"""Action targets are hourly development proxies. Evaluation uses independent minute accounting."""

import numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

root = Path("../quant-math/a2/results")
features = "body wick m6 m24 trend vol risk span pos lag12 lag24 lag36 lag72 depth width accel duration breakout fast1 slow1 node1 pivot flip vwap dense low24 low96 dynamic".split()


def payoff(d, dep, wait=3, hold=24):
    p = d.c - dep * d.atr
    value = np.zeros(len(d))
    hit = np.zeros(len(d), bool)
    mae = np.zeros(len(d))
    for lag in range(1, wait + 1):
        use = ~hit & (d.l.shift(-lag) < p * 0.9995).to_numpy()
        value[use] = (d.c.shift(-lag - hold + 1) / p * 0.9988 / 1.0012 - 1)[use]
        mae[use] = (d.l.rolling(hold).min().shift(-lag - hold + 1) / p - 1)[use]
        hit |= use
    return value, hit, mae


def fit(m):
    d = m.full
    a = m.asset
    base = {
        "BTC": d.trend < -2,
        "ETH": (d.trend > 2) & (d.zone | d.confluence),
        "SOL": d.zone,
    }[a]
    dep = 0.35 if a == "ETH" else 0.5
    v, hit, mae = payoff(d, dep)
    valid = d.usable & (d.t.diff(245) == pd.Timedelta(hours=245))
    tr = (
        valid
        & base
        & (d.t.shift(-30) < "2024")
        & (d.t.shift(-30) - d.t == pd.Timedelta(hours=30))
    ).to_numpy()
    test = (valid & base & (d.t >= "2024")).to_numpy()
    X = d[features].to_numpy(float)
    scale = StandardScaler().fit(X[tr])
    Z = scale.transform(X)
    model = ExtraTreesRegressor(
        n_estimators=80, max_depth=6, min_samples_leaf=22, random_state=4131, n_jobs=1
    ).fit(Z[tr], v[tr])
    n = len(m.f)
    m.value = model.predict(Z[-n:])
    y = (v > 0.05).astype(int)
    info = {
        "fit": int(tr.sum()),
        "test": int(test.sum()),
        "features": features,
        "importance": model.feature_importances_.tolist(),
    }
    if a == "ETH":
        # At expiry use only features known by then. Target is market replacement vs cash.
        _, done, _ = payoff(d, 0.5)
        z = np.c_[
            Z,
            ((d.c.shift(-3) - d.c) / d.atr).to_numpy(),
            (d.l.shift(-1).rolling(3).min().shift(-2) / d.c - 1).to_numpy(),
        ]
        Y = (d.c.shift(-27) / d.o.shift(-4) * 0.9988 / 1.0012 - 1).to_numpy()
        r = Ridge(alpha=25).fit(z[tr & ~done], Y[tr & ~done])
        m.expiry = r.predict(np.nan_to_num(z[-n:]))
        info.update(
            expiry_n=int((tr & ~done).sum()),
            expiry_coef=r.coef_.tolist(),
            intercept=r.intercept_,
        )
    if a == "SOL":
        tail = ExtraTreesRegressor(
            n_estimators=80, max_depth=6, min_samples_leaf=20, random_state=4131
        ).fit(Z[tr], y[tr])
        distZ = Z * np.sqrt(0.25 + len(features) * tail.feature_importances_)
        hist = np.flatnonzero(valid & base)
        records = []
        for i in np.flatnonzero(test):
            js = hist[hist + 27 < i]
            same = np.sign(np.trunc(d.trend.to_numpy()[js] / 2)) == np.sign(
                np.trunc(d.trend.iat[i] / 2)
            )
            dist = np.linalg.norm(distZ[js] - distZ[i], axis=1)

            def retrieve(k, half, select=True):
                ix = np.flatnonzero(np.broadcast_to(select, len(js)))
                idx = ix[np.argsort(dist[ix])[:k]]
                jj = js[idx]
                w = 2 ** (-(i - jj) / half) / (0.1 + dist[idx])
                return [np.average(t[jj], weights=w) for t in (v, y, v + 0.15 * mae)]

            records.append(
                [
                    i,
                    int(js[-1]),
                    *retrieve(100, 4380),
                    *retrieve(100, 2160, same),
                    *retrieve(60, 8760, js % 3 == 0),
                    v[i],
                    y[i],
                ]
            )
        cards = pd.DataFrame(
            records,
            columns="idx last value tail safe state stateTail stateSafe compressed compressedTail compressedSafe actual extreme".split(),
        ).set_index("idx")
        cards["treeTail"] = tail.predict(Z[test])
        info.update(
            tail_importance=tail.feature_importances_.tolist(),
            auc={
                k: roc_auc_score(cards.extreme, cards[k])
                for k in ["tail", "stateTail", "compressedTail", "treeTail"]
            },
        )
        cards.to_csv("../quant-ai/a2/results/mature.csv")
        m.cards = cards.reindex(d.index).iloc[-n:].reset_index(drop=True)
    (root / f"{a}.json").write_text(json.dumps(info, indent=2))
    return v[-n:], hit[-n:]
