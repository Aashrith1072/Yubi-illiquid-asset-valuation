# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

Some corporate bonds rarely trade, so they have no fresh market price. This project guesses the fair price of such a bond from bonds that trade often, and tells you how sure it is.

For every bond it gives:
- a **point estimate** (one best-guess price), and
- a **95% price range** (low to high) that is calibrated: the real price should fall inside it about 95% of the time.

It comes with a **website** (Streamlit) so anyone can try it without reading code.

**Live website:** https://yubi-illiquid-asset-valuation-3waxgfcjye9axh8owug4e6.streamlit.app/

It is hosted on Streamlit Community Cloud. If it shows that the app has gone to sleep, click the button to wake it up and wait about a minute. The website is an extra. The evaluation command is in section 1.

## 1. Quick start

**One command (installs pinned libraries, runs the engine on the sample data, then runs all 14 tests):**

    pip install -r requirements.txt && python src/main_yubi.py && python tests/test_yubi.py

This finishes well under 3 minutes.

**Website (live):** https://yubi-illiquid-asset-valuation-3waxgfcjye9axh8owug4e6.streamlit.app/

**Website (local):**

    streamlit run app.py

Then open http://localhost:8501 in your browser. Press Ctrl + C in the terminal to stop it.

**Docker (optional):**

    docker build -t yubi .
    docker run --rm yubi
    docker run --rm -p 8501:8501 yubi streamlit run app.py --server.address=0.0.0.0

The first docker run trains the model and runs the tests. The second one starts the website.

## 2. The website

**Tab 1 – Price Estimator.** Enter the bond details and click "Get Fair Price".

| Input | Meaning |
|---|---|
| Company Name (Issuer) | Pick a company from the list, or "Other / New Company" |
| Bond Type (sectype) | NSE bond type code, for example DB |
| Coupon Rate (%) | Fixed yearly interest printed on the bond |
| Years Left to Maturity | Years until the bond pays back |
| Today's Government Rate (%) | Government bond yield for the same years left |

The site shows the low, fair and high price (per Rs. 100 face value), the expected yield with its 95% range, a message saying whether the company is known (tighter range) or new (wider range), and a tip on how to use the price when selling.

**Tab 2 – About Data & Model.** Explains where the data came from, the dates and bond types used, simple meanings of the key terms with an example, how to use fair value when selling, the model, the data split and the settings.

For live use, the website trains on the **oldest 14 dates** and calibrates the range on the **newest 3 dates**. It has no test set, because it is built to give the best live estimate. The accuracy numbers in section 8 come from a separate evaluation split (10 train / 3 calibration / 4 test dates).

## 3. Worked example (illustration)

A company bond with 3 years left, 8.0% coupon, and a 3-year government rate of 6.8%.

- The model predicts a spread of 1.93%, so the expected yield is 6.8% + 1.93% = 8.73%.
- Price = 8 / 1.0873 + 8 / 1.0873² + 108 / 1.0873³ = about Rs. 98.14 per Rs. 100 face value.
- With a range of about ±0.78 yield points, the 95% price range is about Rs. 96.21 to Rs. 100.13.

The exact numbers on the website depend on the trained model. This example only shows how the numbers connect.

## 4. How the engine works

1. `data.csv` is loaded (real NSE bond trades joined with FBIL government yields).
2. The data is split **by date** (never randomly): old dates train, middle dates calibrate, newest dates test. This stops the model from seeing the future.
3. A Random Forest predicts the **spread** = bond yield minus government yield. Company risk is the company's average spread in the training data (for training rows, the same day is left out, so a row never sees its own answer).
4. Yield = government yield + predicted spread.
5. Price = discounted cash flows: price = sum of (cash flow / (1 + yield)^time), face value 100.
6. The 95% range is built with split conformal prediction: take the model's errors on the calibration dates and use the error size that covers 95% of them.
7. For a **new company** (never seen in training), whole companies are hidden in 5 grouped folds, the model is tested on the hidden companies, and those errors build a separate, wider range.

## 5. Data

**NSE (National Stock Exchange of India), nseindia.com**
- Where: Debt Market Reports, Corporate Bonds daily reports (`cbm_trd*.csv`, the daily trades) and the Corporate Bond Security Master (`Corporate_bond_report*.csv`, the bond details).
- Used: trade date, ISIN (unique 12-character bond ID), issuer, bond type (sectype), coupon (read from the "Issue Name" column), maturity date, and the weighted average yield of the day.
- The credit rating column in the NSE file is empty, so **no rating is used**.

**FBIL (Financial Benchmarks India), fbil.org.in**
- Where: Fixed Income Securities, G-Sec Valuation / Par Yield archives, sheet "Par Yield" in each daily Excel file (`fbil/*.xls`).
- Used: the government yield for each time length. For each bond it is interpolated (estimated between two known points) to the bond's exact years left on the trade date.

**Result:** 2,816 bond trades on 17 dates (9 Nov to 4 Dec 2026). Rows with under 0.25 years left or yields outside 2% to 25% are removed.

**Bond types (NSE codes):**
- **DB** – debenture, the standard company bond.
- **AT** – bank capital bonds (Tier 1 / Tier 2), riskier and often with no fixed end date.
- **SD** – securitized debt, bonds backed by a bundle of loans.
- **PT** – pass through certificates, where loan repayments pass straight to investors.
- Other NSE categories (PZ, PF, BB, ID, DC, DM, VD, MT, IF, CT) are specialised bonds.

**Rebuild the data table:** `python build_data.py` reads the `nse/` and `fbil/` folders and writes `data.csv`.

## 6. Key terms (simple)

- **Point estimate:** one best guess for the price.
- **Confidence interval (95% range):** low-to-high price range where the real price should fall 95% of the time.
- **Coupon:** the fixed yearly interest percentage printed on the bond.
- **Yield:** the yearly return a buyer earns if they buy at today's price and hold to the end.
- **Spread:** the extra yearly return a company bond pays over a government bond of the same length.
- **Calibration:** your "95% sure" should be right about 95 times out of 100.
- **Illiquid:** hard to buy or sell quickly.

## 7. How to use the fair price when selling

- Start by listing the bond near the **point estimate**.
- If it sells quickly and you hold another bond of the same type, test a higher price (towards the high end of the range).
- If no buyer agrees, lower the price (towards the low end).
- Keep your quote inside the 95% range so it stays realistic.

## 8. Model, settings and results

**Model:** RandomForestRegressor (scikit-learn). It beat gradient boosting in our test (yield MAE 0.42 vs 0.454).

| Setting | Value | Meaning |
|---|---|---|
| n_estimators | 300 | Number of trees averaged together |
| min_samples_leaf | 3 | Minimum trades in each tree end point (stops memorizing noise) |
| random_state | 0 | Fixed seed, so the output is the same every time |
| CONF | 0.95 | Target coverage of the range |
| GroupKFold folds | 5 | Company groups hidden to size the range for new companies |

**Inputs:** years left, coupon, government yield, bond type, company average spread, and a "seen company" flag.

**Results on the test data (last 4 dates, 688 rows; train 1,575 rows, calibration 553 rows):**

| Metric | Value |
|---|---|
| Yield MAE (average error) | 0.344 points (baseline, bond type average: 1.243) |
| Yield RMSE | 0.554 points |
| Price MAE | 0.64 |
| Coverage of the 95% range | 92.2% (known companies 91.9%, 665 rows) |
| New companies | 23 rows only: MAE 0.616, coverage 100% (too few rows to trust) |
| Range width | 1.57 points (known), 5.87 points (new) |
| Speed | 15 ms per estimate |

**Environment:** Python 3.12.4, numpy 2.2.3, pandas 3.1.2, scikit-learn 1.10.0, streamlit 1.68.0, Windows 11.

## 9. Tests (14, all pass)

`python tests/test_yubi.py` checks the rules that must never break:
- price is always above 0, and low price <= price <= high price
- the yield range is symmetric around the guess
- the same input always gives the same output
- higher yield gives lower price
- coupon equal to yield gives price 100 (par)
- the zero-coupon formula matches 100 / (1 + y)^t
- a bond maturing today gives face value 100, and fractional years work
- negative or missing inputs are rejected
- a new company gets a wider range than a known company
- an unknown bond type still works, and an extreme input (30 years, 9% base rate) still gives a valid price
- no future dates leak into training

## 10. Folder structure

    yubi-challenge/
    ├── README.md
    ├── SUBMISSION.md
    ├── Dockerfile
    ├── requirements.txt       (pinned versions)
    ├── app.py                 (Streamlit website)
    ├── data.csv               (training table, 2,816 rows, 17 dates)
    ├── build_data.py          (rebuilds data.csv from nse/ and fbil/)
    ├── nse/                   (NSE trade files + Security Master)
    ├── fbil/                  (FBIL government yield files)
    ├── src/main_yubi.py       (engine: pricing, model, ranges, evaluation)
    ├── tests/test_yubi.py     (14 invariant and edge-case tests)
    └── experiments/           (earlier model comparisons)

## 11. Deployment

The website is deployed on Streamlit Community Cloud:

**https://yubi-illiquid-asset-valuation-3waxgfcjye9axh8owug4e6.streamlit.app/**

- Source: this GitHub repository, branch `main`, main file `app.py`.
- Libraries come from `requirements.txt` (pinned versions).
- The site trains the model when it starts (oldest 14 dates train, newest 3 dates calibrate), so the first load can take a short time.
- The site is an extra. The evaluation uses the one command in section 1 and the 14 tests. The accuracy numbers in section 8 were measured locally (Python 3.12.4).

## 12. Limits (honest notes)

- Only 17 days of data.
- Coverage is 92.2%, a little below the promised 95%.
- Only 23 test rows come from new companies, so that result is not reliable.
- No credit rating is used, because the NSE rating column is empty.
- The data covers a short period, so the model may need re-training when the market changes.
- The live website may sleep when nobody uses it. Click the wake-up button and wait about a minute.