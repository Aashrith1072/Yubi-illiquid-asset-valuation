import glob, os, re
import numpy as np
import pandas as pd

# 1. Government yield curve for each date (FBIL files)
curves = {}
for path in glob.glob("fbil/**/*.xls*", recursive=True):
    m = re.search(r"(\d{2})(\d{2})(\d{4})", os.path.basename(path))
    if not m:
        continue
    date = f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    raw = pd.read_excel(path, sheet_name="Par Yield", header=None)
    start = raw[raw[0].astype(str).str.contains("Tenor", na=False)].index[0] + 1
    sub = raw.iloc[start:, [0, 2]].apply(pd.to_numeric, errors="coerce").dropna()
    sub.columns = ["tenor", "gsec"]
    sub = sub.sort_values("tenor")
    curves[date] = (sub["tenor"].values, sub["gsec"].values)
print("FBIL dates loaded:", len(curves))

# 2. Bond details (master file)
mf = glob.glob("nse/**/Corporate_bond_report*.csv", recursive=True)[0]
mas = pd.read_csv(mf, skiprows=5, encoding="latin1")
mas.columns = [str(c).strip() for c in mas.columns]
master = pd.DataFrame({
    "isin": mas["ISIN"].astype(str).str.strip(),
    "issuer": mas["Issuer"].astype(str).str.strip(),
    "sectype": mas["Sectype"].astype(str).str.strip(),
    "coupon": pd.to_numeric(mas["Issue Name"].astype(str).str.extract(r"([\d.]+)\s*%")[0], errors="coerce"),
    "maturity": pd.to_datetime(mas["Maturity Date"], format="%d-%b-%Y", errors="coerce"),
}).dropna(subset=["isin", "coupon", "maturity"]).drop_duplicates("isin")
print("Bonds in master with coupon and maturity:", len(master))

# 3. Daily trades
rows = []
for path in glob.glob("nse/**/cbm_trd*.csv", recursive=True):
    m = re.search(r"(\d{4})(\d{2})(\d{2})", os.path.basename(path))
    date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    if date not in curves:
        continue
    t = pd.read_csv(path, encoding="latin1")
    t.columns = [str(c).strip() for c in t.columns]
    ycol = [c for c in t.columns if "Weighted Average Yield" in c][0]
    rows.append(pd.DataFrame({
        "date": date,
        "isin": t["ISIN"].astype(str).str.strip(),
        "actual_yield": pd.to_numeric(t[ycol], errors="coerce"),
    }).dropna())
trades = pd.concat(rows, ignore_index=True)
print("Trades loaded:", len(trades), "on", trades["date"].nunique(), "dates")

# 4. Join + government yield for same years left
df = trades.merge(master, on="isin", how="inner")
df["years_left"] = (df["maturity"] - pd.to_datetime(df["date"])).dt.days / 365.25
df = df[(df["years_left"] > 0.25) & (df["actual_yield"].between(2, 25))].copy()
df["gsec_pct"] = [float(np.interp(y, *curves[d])) for d, y in zip(df["date"], df["years_left"])]
df["spread"] = df["actual_yield"] - df["gsec_pct"]
cols = ["date", "isin", "issuer", "sectype", "years_left", "coupon", "actual_yield", "gsec_pct", "spread"]
df = df.sort_values(["date", "isin"])[cols]
df.to_csv("data.csv", index=False)
print("SUCCESS: data.csv rows =", len(df), "| dates =", df["date"].nunique())
print(df.head(5).to_string())
