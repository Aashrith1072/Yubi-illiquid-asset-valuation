import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor

# ---- 1. Load data ----
df = pd.read_csv("data.csv")
dates = sorted(df["date"].unique())
print("Rows:", len(df), "| Dates:", len(dates))

# ---- 2. Split by TIME ----
n = len(dates)
tr_d, ca_d, te_d = dates[: int(n * .6)], dates[int(n * .6): int(n * .8)], dates[int(n * .8):]
tr, ca, te = df.date.isin(tr_d), df.date.isin(ca_d), df.date.isin(te_d)
print("Train dates:", len(tr_d), "| Calibration dates:", len(ca_d), "| Test dates:", len(te_d))

# ---- 3. NEW FEATURE: company risk = company's average spread in TRAINING dates only ----
gmean = df.loc[tr, "spread"].mean()                      # average of all (for new companies)
tr_df = df[tr]
tot = tr_df.groupby("issuer").spread.agg(["sum", "count"])
by_day = tr_df.groupby(["issuer", "date"]).spread.agg(["sum", "count"])

df["issuer_avg"] = gmean
df["issuer_seen"] = 0.0
# Calibration + test rows: use the company's average from all training rows
known = df.issuer.isin(tot.index) & ~tr
df.loc[known, "issuer_avg"] = df.loc[known, "issuer"].map(tot["sum"] / tot["count"])
df.loc[known, "issuer_seen"] = 1.0
# Training rows: leave out the SAME day, so the row never sees its own answer (no cheating)
for i in df.index[tr]:
    iss, d = df.at[i, "issuer"], df.at[i, "date"]
    s, c = tot.loc[iss, "sum"], tot.loc[iss, "count"]
    if (iss, d) in by_day.index:
        s -= by_day.loc[(iss, d), "sum"]; c -= by_day.loc[(iss, d), "count"]
    if c > 0:
        df.at[i, "issuer_avg"] = s / c; df.at[i, "issuer_seen"] = 1.0

# ---- 4. Inputs ----
X = pd.get_dummies(df[["years_left", "coupon", "gsec_pct", "issuer_avg", "issuer_seen", "sectype"]],
                   columns=["sectype"]).astype(float)
y = df["spread"]

# ---- 5. Train ----
model = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1)
model.fit(X[tr], y[tr])

# ---- 6. Honest 95% range (conformal) ----
CONF = 0.95
err = np.sort(np.abs(y[ca] - model.predict(X[ca])))
Q = err[min(len(err) - 1, int(np.ceil((len(err) + 1) * CONF)) - 1)]

# ---- 7. Results on TEST rows only ----
t = df[te].copy()
t["pred_yield"] = t.gsec_pct + model.predict(X[te])
t["low"], t["high"] = t.pred_yield - Q, t.pred_yield + Q
t["inside"] = (t.actual_yield >= t.low) & (t.actual_yield <= t.high)
base = df[tr].groupby("sectype").spread.mean()
t["base_yield"] = t.gsec_pct + t.sectype.map(base).fillna(gmean)
e, eb = t.actual_yield - t.pred_yield, t.actual_yield - t.base_yield
print("\n--- TEST RESULTS (with company risk feature) ---")
print("MAE  model   :", round(e.abs().mean(), 3))
print("RMSE model   :", round(np.sqrt((e ** 2).mean()), 3))
print("MAE  baseline:", round(eb.abs().mean(), 3))
print("Promised coverage:", CONF, "| Actual coverage:", round(t.inside.mean(), 3))
print("Average range width:", round(2 * Q, 3), "yield points")
new = t.issuer_seen == 0
if new.sum() > 0:
    print("\nBonds from NEW issuers (like illiquid bonds):", int(new.sum()))
    print("MAE  :", round(e[new].abs().mean(), 3), "| Coverage:", round(t.inside[new].mean(), 3))

# ---- 8. Price ----
def bond_price(coupon, yld, years, face=100.0):
    if years <= 0: return face
    times = np.arange(years, 0, -1.0)[::-1]
    cf = np.full(len(times), face * coupon / 100); cf[-1] += face
    return float(np.sum(cf / (1 + yld / 100) ** times))
t["true_price"] = [bond_price(c, a, y) for c, a, y in zip(t.coupon, t.actual_yield, t.years_left)]
t["pred_price"] = [bond_price(c, p, y) for c, p, y in zip(t.coupon, t.pred_yield, t.years_left)]
t["p_low"] = [bond_price(c, h, y) for c, h, y in zip(t.coupon, t.high, t.years_left)]
t["p_high"] = [bond_price(c, l, y) for c, l, y in zip(t.coupon, t.low, t.years_left)]
print("\nPrice MAE:", round((t.true_price - t.pred_price).abs().mean(), 3),
      "| Price coverage:", round(((t.true_price >= t.p_low) & (t.true_price <= t.p_high)).mean(), 3))
print(t[["date", "issuer", "years_left", "coupon", "actual_yield", "pred_yield", "low", "high", "true_price", "pred_price"]].head(8).round(2).to_string(index=False))
