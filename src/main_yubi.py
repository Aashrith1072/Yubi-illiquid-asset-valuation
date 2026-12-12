# =====================================================================
# Problem 2: Illiquid Asset Valuation & Uncertainty Calibration
#
# Idea: a bond that rarely trades has no fresh price. We guess its yield
# (average yearly return a buyer wants) from bonds that trade often,
# then turn that yield into a price and give an honest 95% range.
#
# Run: python src/main_yubi.py
# =====================================================================
import os, sys, time, platform
import numpy as np, pandas as pd, sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data.csv")
CONF = 0.95            # promised coverage of the range
FACE = 100.0           # face value of a bond


# ---------------------------------------------------------------------
# 1. BOND PRICE (discounting): price = sum of [cash flow / (1 + yield)^time]
# ---------------------------------------------------------------------
def bond_price(coupon_pct, yield_pct, years, face=FACE):
    """Price of a bond with yearly coupons. Works for fractional years."""
    if years <= 0:                                   # edge case: already matured
        return face
    y = yield_pct / 100.0
    times = np.arange(years, 0, -1.0)[::-1]          # 3 -> [1,2,3]; 2.5 -> [0.5,1.5,2.5]
    cash = np.full(len(times), face * coupon_pct / 100.0)
    cash[-1] += face                                 # face value comes back at the end
    return float(np.sum(cash / (1 + y) ** times))


# ---------------------------------------------------------------------
# 2. DATA + FEATURES
# Data columns (made by build_data.py):
#   date, isin, issuer, sectype, years_left, coupon,
#   actual_yield (real yield of the trade), gsec_pct (government yield, same years left)
# We predict spread = actual_yield - gsec_pct (extra return for risk).
# ---------------------------------------------------------------------
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df["spread"] = df["actual_yield"] - df["gsec_pct"]
    return df


def split_by_time(df):
    """Old dates train, middle dates calibrate (build the range), newest dates test.
    Never random, so the model cannot peek at the future."""
    dates = sorted(df["date"].unique())
    n = len(dates)
    train_d, calib_d, test_d = dates[: int(n * .6)], dates[int(n * .6): int(n * .8)], dates[int(n * .8):]
    return (df[df.date.isin(train_d)].copy(), df[df.date.isin(calib_d)].copy(),
            df[df.date.isin(test_d)].copy())


class IssuerRisk:
    """Company risk = the company's average spread in TRAINING data only.
    For a company never seen in training, we use the average of all companies."""

    def __init__(self, train):
        self.global_mean = train["spread"].mean()
        g = train.groupby("issuer")["spread"].agg(["sum", "count"])
        self.mean = (g["sum"] / g["count"]).to_dict()

    def for_training_rows(self, train):
        """Leave out the SAME day for each row, so a row never sees its own answer."""
        tot_s = train.groupby("issuer")["spread"].transform("sum")
        tot_c = train.groupby("issuer")["spread"].transform("count")
        day_s = train.groupby(["issuer", "date"])["spread"].transform("sum")
        day_c = train.groupby(["issuer", "date"])["spread"].transform("count")
        c = tot_c - day_c
        avg = ((tot_s - day_s) / c.where(c > 0)).fillna(self.global_mean)
        return avg.values, (c > 0).astype(float).values

    def for_other_rows(self, issuers):
        known = np.array([i in self.mean for i in issuers])
        avg = np.array([self.mean.get(i, self.global_mean) for i in issuers])
        return avg, known.astype(float)


class Engine:
    """Trains the model and answers estimate() calls."""

    def __init__(self, df):
        self.train, self.calib, self.test = split_by_time(df)
        self.risk = IssuerRisk(self.train)

        # inputs for training rows (company average without the same day)
        avg, seen = self.risk.for_training_rows(self.train)
        self.train["issuer_avg"], self.train["issuer_seen"] = avg, seen
        self.columns = None
        Xtr = self._features(self.train, fit=True)

        self.model = RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                           random_state=0, n_jobs=-1)
        self.model.fit(Xtr, self.train["spread"])
        self.model.set_params(n_jobs=1)    # one thread at predict time -> exactly the same output every call

        # two honest ranges: one for known companies, a wider one for new companies
        for part in (self.calib, self.test):
            a, s = self.risk.for_other_rows(part["issuer"].tolist())
            part["issuer_avg"], part["issuer_seen"] = a, s
        err = (self.calib["spread"] - self.model.predict(self._features(self.calib))).abs()
        seen_mask = self.calib["issuer_seen"] == 1
        self.q_seen = self._conformal(err[seen_mask].values)
        # errors on companies never seen: many from grouped folds + the few in calibration dates
        new_err = np.concatenate([self._unseen_issuer_errors(), err[~seen_mask].values])
        q_new = self._conformal(new_err) if len(new_err) > 0 else np.nan
        # never go narrower than the known-company range
        self.q_new = max(q_new, self.q_seen) if not np.isnan(q_new) else 2 * self.q_seen

    def _unseen_issuer_errors(self, folds=5):
        """Hide whole companies, train on the rest, and measure the error on the hidden companies.
        This copies the real illiquid case (a company the model has no history for)."""
        d = self.train.reset_index(drop=True)
        k = min(folds, d["issuer"].nunique())
        if k < 2:
            return np.array([])
        out = []
        for rest_i, hid_i in GroupKFold(n_splits=k).split(d, groups=d["issuer"]):
            rest, hid = d.iloc[rest_i].copy(), d.iloc[hid_i].copy()
            risk = IssuerRisk(rest)
            rest["issuer_avg"], rest["issuer_seen"] = risk.for_training_rows(rest)
            hid["issuer_avg"], hid["issuer_seen"] = risk.global_mean, 0.0
            m = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=0, n_jobs=1)
            m.fit(self._features(rest), rest["spread"])
            out.append((hid["spread"] - m.predict(self._features(hid))).abs().values)
        return np.concatenate(out)

    @staticmethod
    def _conformal(errors):
        """Pick the error size that covers CONF of the calibration errors."""
        e = np.sort(errors)
        k = int(np.ceil((len(e) + 1) * CONF)) - 1
        return float(e[min(k, len(e) - 1)])

    def _features(self, d, fit=False):
        X = pd.get_dummies(d[["years_left", "coupon", "gsec_pct", "issuer_avg", "issuer_seen", "sectype"]],
                           columns=["sectype"]).astype(float)
        if fit:
            self.columns = list(X.columns)
        return X.reindex(columns=self.columns, fill_value=0.0)

    def estimate(self, sectype, years_left, gsec, coupon, issuer=None):
        """Main function: yield guess, price guess, and 95% price range."""
        for name, v in (("years_left", years_left), ("gsec", gsec), ("coupon", coupon)):
            if v is None or not np.isfinite(v):
                raise ValueError(f"{name} must be a number")
        if years_left < 0 or coupon < 0 or gsec < 0:
            raise ValueError("years_left, gsec and coupon must not be negative")
        avg, seen = self.risk.for_other_rows([issuer])
        row = pd.DataFrame({"years_left": [years_left], "coupon": [coupon], "gsec_pct": [gsec],
                            "issuer_avg": avg, "issuer_seen": seen, "sectype": [sectype]})
        spread = float(self.model.predict(self._features(row))[0])
        y = gsec + spread
        q = self.q_seen if seen[0] == 1 else self.q_new
        return dict(predicted_yield=y, y_low=y - q, y_high=y + q, issuer_known=bool(seen[0]),
                    price=bond_price(coupon, y, years_left),
                    p_low=bond_price(coupon, y + q, years_left),            # higher yield = lower price
                    p_high=bond_price(coupon, max(y - q, 0.0), years_left))


_ENGINE = None
def get_engine():
    """Build the engine once and reuse it (used by tests too)."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Engine(load_data())
    return _ENGINE


# ---------------------------------------------------------------------
# 3. RESULTS ON TEST DATA ONLY
# ---------------------------------------------------------------------
def evaluate(eng):
    t = eng.test.copy()
    t["predicted_yield"] = t.gsec_pct + eng.model.predict(eng._features(t))
    q = np.where(t.issuer_seen == 1, eng.q_seen, eng.q_new)
    t["y_low"], t["y_high"] = t.predicted_yield - q, t.predicted_yield + q
    t["inside"] = (t.actual_yield >= t.y_low) & (t.actual_yield <= t.y_high)
    base = eng.train.groupby("sectype").spread.mean()            # baseline: average spread of same bond type
    t["base_yield"] = t.gsec_pct + t.sectype.map(base).fillna(eng.risk.global_mean)
    t["true_price"] = [bond_price(c, a, y) for c, a, y in zip(t.coupon, t.actual_yield, t.years_left)]
    t["pred_price"] = [bond_price(c, p, y) for c, p, y in zip(t.coupon, t.predicted_yield, t.years_left)]
    t["p_low"] = [bond_price(c, h, y) for c, h, y in zip(t.coupon, t.y_high, t.years_left)]
    t["p_high"] = [bond_price(c, max(l, 0.0), y) for c, l, y in zip(t.coupon, t.y_low, t.years_left)]
    t["price_inside"] = (t.true_price >= t.p_low) & (t.true_price <= t.p_high)
    return t


def main():
    t0 = time.time()
    eng = get_engine()
    t = evaluate(eng)
    e = t.actual_yield - t.predicted_yield
    eb = t.actual_yield - t.base_yield
    new = t.issuer_seen == 0

    print("=" * 70)
    print("PART A: POINT ESTIMATE (one best guess) + 95% RANGE, TEST DATA ONLY")
    print("=" * 70)
    print(t[["date", "issuer", "years_left", "coupon", "actual_yield", "predicted_yield", "y_low", "y_high",
             "true_price", "pred_price", "p_low", "p_high"]].head(10).round(2).to_string(index=False))

    print("\nPART B: ACCURACY (test data)")
    print("Rows: train", len(eng.train), "| calibration", len(eng.calib), "| test", len(t))
    print("Yield MAE (average error)   :", round(e.abs().mean(), 3), "% points")
    print("Yield RMSE                  :", round(float(np.sqrt((e ** 2).mean())), 3), "% points")
    print("Baseline MAE (bond type avg):", round(eb.abs().mean(), 3), "% points")
    print("Price MAE                   :", round((t.true_price - t.pred_price).abs().mean(), 3))

    print("\nPART C: CALIBRATION (is the range honest?)")
    print("Promised coverage           :", CONF)
    print("Actual yield coverage       :", round(t.inside.mean(), 3))
    print("Actual price coverage       :", round(t.price_inside.mean(), 3))
    print("Range width, known issuers  :", round(2 * eng.q_seen, 3), "% points")
    print("Range width, new issuers    :", round(2 * eng.q_new, 3), "% points")
    print("Known-issuer rows           :", int((~new).sum()), "| MAE", round(e[~new].abs().mean(), 3),
          "| coverage", round(t.inside[~new].mean(), 3))
    if new.sum() > 0:
        print("NEW-issuer rows (illiquid)  :", int(new.sum()), "| MAE", round(e[new].abs().mean(), 3),
              "| coverage", round(t.inside[new].mean(), 3))

    t1 = time.time()
    for _ in range(200):
        eng.estimate("DB", 3, 6.5, 8.0, issuer="REC LTD")
    ms = (time.time() - t1) / 200 * 1000
    print("\nPART D: ENVIRONMENT + SPEED")
    print("Python", sys.version.split()[0], "| numpy", np.__version__, "| pandas", pd.__version__,
          "| scikit-learn", sklearn.__version__, "|", platform.platform())
    print("Time per estimate():", round(ms, 2), "ms | Whole script:", round(time.time() - t0, 2), "s")
    print("\nNOTE: no credit rating column is available (NSE file has it empty).")
    print("Company risk is learned from the company's own average spread in training dates.")


if __name__ == "__main__":
    main()
