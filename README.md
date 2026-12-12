# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

Prices bonds that rarely trade. For each bond the engine gives a **point estimate** (one best-guess price) and a **95% price range** that is calibrated (the real value falls inside it about 95% of the time).

## Run (one command)

    pip install -r requirements.txt && python src/main_yubi.py && python tests/test_yubi.py

Runs end to end on the sample data (`data.csv`) in about 10 seconds. It trains the model, prints the results on test data, then runs 14 automated tests.

Docker alternative:

    docker build -t yubi . && docker run --rm yubi

## Execution flow

1. `data.csv` is loaded (real NSE bond trades joined with FBIL government yields).
2. Data is split **by date**: old dates train, middle dates calibrate, newest dates test.
3. Spread (bond yield minus government yield) is predicted with a Random Forest. Company risk = the company's average spread in training data.
4. Yield = government yield + predicted spread. Price = discounted cash flows.
5. A 95% range is built with split conformal prediction. New companies get a separate, wider range built from errors on hidden companies.
6. Results are printed for test data only (accuracy, coverage, range width, speed).

## Folder structure

    yubi-challenge/
    ├── README.md
    ├── SUBMISSION.md
    ├── Dockerfile
    ├── requirements.txt       (pinned versions)
    ├── data.csv               (training table, 2,816 rows, 17 dates)
    ├── build_data.py          (rebuilds data.csv from nse/ and fbil/)
    ├── nse/                   (NSE Bhavcopy + Security Master files)
    ├── fbil/                  (FBIL government yield files)
    ├── src/main_yubi.py       (engine: pricing, model, ranges, evaluation)
    ├── tests/test_yubi.py     (14 invariant and edge-case tests)
    └── experiments/           (earlier model comparisons)

## Data

- `nse/cbm_trd*.csv`: daily traded bonds (ISIN, yield). `nse/Corporate_bond_report*.csv`: bond details (issuer, coupon, maturity).
- `fbil/*.xls`: FBIL par yield curve (government yield for each time length).
- Rebuild the table with `python build_data.py`.
- The NSE credit rating column is empty, so no rating is used.

## Results (test data, last 4 dates, 688 rows)

| Metric | Value |
|---|---|
| Yield MAE | 0.344 points (baseline 1.243) |
| Price MAE | 0.64 |
| Coverage of the 95% range | 92.2% |
| Speed | 15 ms per estimate |

## Limits

Only 17 days of data. Coverage is a little below 95%. Only 23 test rows come from new companies, so that result is not reliable.