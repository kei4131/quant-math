import numpy as np
import pandas as pd
from zones import measure, label

c = np.arange(300) + 100.0
d = pd.DataFrame(
    dict(
        t=pd.date_range("2020", periods=300, freq="h"), o=c, h=c + 2, l=c - 1, c=c, v=c
    )
)
f = measure(d)
assert np.isclose(label(d)[200], 312 / 301 - 1)
d.loc[221:, "c"] *= 2
pd.testing.assert_frame_equal(f.iloc[:221], measure(d).iloc[:221])
d.t = d.t.where(d.index < 210, d.t + pd.Timedelta(hours=1))
assert np.isnan(label(d)[200]) and not measure(d).valid[210]
