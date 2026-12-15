"""All-event contrasts use overlaps for diagnosis only."""

import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
from actions import out
from learn import root
from economy import out as fusion


def year(v):
    return (pd.Timestamp("2024") + pd.to_timedelta(v, unit="m")).dt.year


rows = []
for a in ["BTC", "ETH"]:
    d = pd.read_csv(out / (a + "_events.csv.gz")).query("s>=0 and s+1800<=1553940")
    for y, g in d.groupby(year(d.s)):
        hit = g.hit == 1
        c = g.confirmed == 1
        passgate = g.joint == 1
        rows.append(
            dict(
                asset=a,
                year=y,
                n=len(g),
                hit=hit.mean(),
                p_fill=g.phit.mean(),
                auc_fill=roc_auc_score(hit, g.phit),
                brier=brier_score_loss(hit, g.phit),
                auc_recovery=roc_auc_score(g.market > 0, g.precover),
                conditional=g.base[hit].mean(),
                post_prediction=g.post[hit].mean(),
                post_corr=g.post[hit].corr(g.base[hit]),
                fast=g.base[g.early_hit].mean(),
                late=g.base[hit & ~g.early_hit].mean(),
                missed=g.market[~hit].mean(),
                at_market=g.market.mean(),
                wait=g.wait.mean(),
                n_confirm=c.sum(),
                confirmed=g.wait[c].mean(),
                unconfirmed=g.wait[~c].mean(),
                chase=g.chase.mean(),
                benefit_vs_market=(g["confirm"] - g.market).mean(),
                skipped_market=g.market[~c].mean(),
                kept=passgate.sum(),
                kept_bp=g.base[passgate].mean(),
                rejected_bp=g.base[~passgate].mean(),
                kept_filled=g.base[passgate & hit].mean(),
                rejected_filled=g.base[~passgate & hit].mean(),
            )
        )
pd.DataFrame(rows).to_csv(out / "contrasts.csv", index=False)
t = pd.read_csv(root / "memory.csv")
groups = []
for k in ["static", "quality", "aligned", "switch"]:
    for (y, h, j), g in t.groupby([year(t.s), t.dynamic > 0, t[k] > 0]):
        groups.append(
            dict(
                year=y,
                alternative=k,
                dyn=h,
                alt=j,
                n=len(g),
                hits=g.hit.sum(),
                avg=g.net.mean(),
                filled=g.net[g.hit].mean(),
                new_weight=g.new_share.mean(),
                effective=g.ess.mean(),
                worst=g.net.min(),
                best=g.net.max(),
            )
        )
pd.DataFrame(groups).to_csv(root / "differences.csv", index=False)
gates = pd.read_csv(root / "reliability.csv.gz")
assert (gates["last"] <= gates.s).all()
gates["event"] = gates.groupby("expert").change.diff()
gates[gates.event.fillna(0) != 0].to_csv(root / "switches.csv", index=False)
for prefix in ["", "second_"]:
    z = pd.read_csv(fusion / (prefix + "orders.csv.gz"))
    assert ((z.j < 0) | ((z.j >= z.post) & (z.j < z.end))).all()
    assert (z.budget > 0).all()
    z["year"] = year(z.s)
    z["filled"] = z.j >= 0
    z.groupby(["model", "year", "expert"]).agg(
        orders=("s", "size"), fills=("filled", "sum"), cash=("pnl", "sum")
    ).to_csv(fusion / (prefix + "cash.csv"))
    z = z[z.filled]
    z["day"] = (z.end - 1) // 1440
    legs = z[
        z.model.isin(
            ["B2", "E1", "S3", "E7", "S_quality", "E_retest", "B_joint", "E_joint"]
        )
    ]
    if len(legs):
        legs.pivot_table(
            index="day", columns="model", values="net", aggfunc="sum"
        ).reindex(range(1080)).fillna(0).corr().to_csv(fusion / "correlation.csv")
from pathlib import Path
import pickle

with open("cache/a4/streams.pkl", "rb") as fp:
    book, P, f = pickle.load(fp)
diff = []
context = []
for key in ["S3", "S4"]:
    base = set(p.s for p in book[key])
    for tag in [
        key + "_static",
        "S_static" if key == "S3" else "S4_permanent",
        "S_quality",
    ]:
        alt = set(p.s for p in book[tag])
        z = t.assign(year=year(t.s), base=t.s.isin(base), alt=t.s.isin(alt))
        for (y, b, c), g in z.groupby(["year", "base", "alt"]):
            diff.append(
                [
                    key,
                    tag,
                    y,
                    b,
                    c,
                    len(g),
                    g.hit.sum(),
                    g.net.mean(),
                    g.net[g.hit].mean(),
                    g.net.min(),
                    g.net.max(),
                ]
            )
pd.DataFrame(
    diff,
    columns="expert other year original alternate signals hits mean_bp filled_bp worst best".split(),
).to_csv(root / "overlap.csv", index=False)
# Held-out-by-time diagnostic strata. Use historical observations only at signal.
from actions import enrich
from frozen_features import extend

for a in ["BTC", "ETH"]:
    d = extend(a, pd.read_pickle("cache/a3/" + a + ".pkl"))
    enrich(d)
    z = (
        pd.read_csv(out / (a + "_events.csv.gz"))
        .query("s>=0 and s+1800<=1553940")
        .reset_index(drop=True)
    )
    x = d.tail(len(f[a])).iloc[z.s // 60 - 1].reset_index(drop=True)
    for name, flag in dict(
        rising_low=x.lowrise > 0,
        reduced_decline=x.slope > 0,
        volatility_contracts=x.contract < 0,
        recovery_volume=(x.wick > 0) & (x.vol > 0),
        conflict=x.m6 * x.trend < 0,
        broken=x.support < 0,
    ).items():
        for (y, b), g in z.groupby([year(z.s), flag]):
            context.append(
                [
                    a,
                    name,
                    y,
                    b,
                    len(g),
                    g.hit.mean(),
                    g.market.mean(),
                    g.base.mean(),
                    g.base[g.hit == 1].mean(),
                    g.wait[g.confirmed == 1].mean(),
                ]
            )
pd.DataFrame(
    context,
    columns="asset feature year present n fill market_bp base_bp filled_bp confirm_bp".split(),
).to_csv(out / "regimes.csv", index=False)
