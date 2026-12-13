# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** KATAKAM AASHRITH
**Institution & Roll Identifier:** IIT Delhi | 2023MT10617
**GitHub Repository Link:** https://github.com/Aashrith1072/Yubi-illiquid-asset-valuation
**Target Commit Hash:** Final commit SHA will be provided separately to the campus coordinator.

## 1. Problem Definition
Some corporate bonds rarely trade, so they have no fresh price. The engine takes a bond's details and returns (a) a point estimate of its price and (b) a calibrated 95% price range: the real value should fall inside it about 95% of the time.

## 2. Solution Approach with Use Case
**User flow (website or code):**
1. The user enters bond type, years left, coupon, government yield for the same years left, and the issuer (or "new company").
2. The engine predicts the spread (extra return for risk) and adds it to the government yield to get the yield.
3. It discounts the bond's cash flows at that yield to get the price.
4. It shows the fair price, the 95% range, and whether the issuer is known (tight range) or new (wider range).

**Trade-offs:**
- Predict spread, not price: spreads of different bonds are comparable; prices are not.
- NSE's rating column is empty, so company risk is the issuer's average spread in past data.
- Random forest beat gradient boosting (MAE 0.42 vs 0.454).
- Time-based split, never random, to avoid future leakage.

## 3. User Interface Design
A Streamlit website with two tabs. Run it locally with `streamlit run app.py` or open the deployed site: https://yubi-illiquid-asset-valuation-3waxgfcjye9axh8owug4e6.streamlit.app/ (an optional extra).
- **Price Estimator:** dropdowns for issuer and bond type, number inputs for coupon, years left and government rate. It shows low, fair and high prices, the expected yield, a known/new company message and a listing tip.
- **About Data & Model:** data sources, bond type codes, simple term meanings with an example, selling guidance, model settings.

The site trains on the oldest 14 dates and calibrates on the newest 3. Benchmarks below use the evaluation split (10/3/4).

## 4. System Architecture & Technical Approach
**Formulation:** spread = traded yield − government yield (FBIL par yield, interpolated to the bond's years left). Price = Σ cash flow / (1 + y)^t, face value 100.
**Model:** RandomForestRegressor (300 trees, `min_samples_leaf=3`, `random_state=0`). Inputs: years left, coupon, government yield, bond type, issuer average spread, "seen issuer" flag. Training rows use the issuer average with the same day left out.
**Range:** split conformal prediction (95th-percentile absolute error on calibration dates). For new issuers, whole companies are hidden in 5 grouped folds, and those errors build a separate, wider range.
**Data:** 2,816 real NSE bond trades (Bhavcopy + Security Master), 17 dates (9 Nov–4 Dec 2026), joined with FBIL government yields.

## 5. Invariants, Concurrency & Edge Conditions
**Invariants (14 automated tests, all pass):** price > 0; p_low ≤ price ≤ p_high; symmetric yield range; identical output for identical input (predict uses one thread); higher yield gives lower price; coupon = yield gives par; zero-coupon formula; no future dates in training.
**Edge cases:** maturity today, fractional years, negative or NaN inputs (rejected), unseen issuer, unknown bond type, extreme input (30 years, 9% base). `estimate` only reads the model, so concurrent calls are safe.

## 6. Empirical Benchmarks & Performance Metrics
Test = last 4 dates, 688 rows (train 1,575, calibration 553).
- Yield MAE 0.344 points, RMSE 0.554 (baseline, bond-type average: 1.243).
- Price MAE 0.64.
- 95% range coverage: 92.2% (known issuers 91.9%, 665 rows).
- New issuers: only 23 test rows, MAE 0.616, coverage 100%. Too few to trust.
- Range width: 1.57 points (known), 5.87 (new).
- Speed: 15 ms per estimate.
- Environment: Python 3.12.4, numpy 2.2.3, pandas 3.1.2, scikit-learn 1.10.0, streamlit 1.68.0, Windows 11.

**Limits:** coverage below 95%; only 17 days of data; no credit rating.

## 7. Trade-Off Analysis & Scalability Limits
- Simple model: easy to explain, weak for brand-new issuers. Wider range for new issuers: safer, less useful.
- At 10× data: the grouped-fold step (5 fits) and per-call pandas work (15 ms) are the bottlenecks. Fix: batch `estimate`, cache the issuer table, fewer folds or a faster boosted model.

## 8. AI Assistance Audit Log
**Tool:** Claude (Anthropic) for code, debugging, explanations and the website.
**Flaws found and fixed:**
1. The first data script took the wrong column as coupon ("Step up Coupons") and dropped every bond because the rating column was empty (0 rows). I read the coupon from "Issue Name" and removed the rating requirement.
2. `test_deterministic` failed: multi-threaded random forest prediction summed in different orders. I set one thread at predict time.
3. One shared range gave new issuers only 74% coverage. I added the separate range from grouped folds.