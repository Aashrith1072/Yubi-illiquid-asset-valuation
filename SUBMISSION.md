# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** KATAKAM AASHRITH
**Institution & Roll Identifier:** IIT Delhi | 2023MT10617
**GitHub Repository Link:** https://github.com/Aashrith1072/Yubi-illiquid-asset-valuation
**Target Commit Hash:** Final commit SHA will be provided separately to the campus coordinator.

## 1. Problem Definition
Some corporate bonds rarely trade, so they have no fresh market price. The engine takes a bond's details and returns (a) a point estimate of its price and (b) a 95% price range that is calibrated: the real value should fall inside the range about 95% of the time.

## 2. Solution Approach with Use Case
**User flow:**
1. The user enters bond type, years left, coupon, government yield for the same years left, and (optionally) the issuer name.
2. The engine predicts the spread (extra return for risk) and adds it to the government yield to get the yield.
3. It discounts the bond's cash flows at that yield to get the price.
4. It returns the price and a 95% range. The range is wider if the issuer is new to the engine.

**Trade-offs:**
- Predict spread, not price: spreads of different bonds are comparable; prices are not.
- NSE's rating column is empty, so company risk is the issuer's average spread in past data. For unseen issuers, the average of all issuers is used.
- Random forest beat gradient boosting in our test (MAE 0.42 vs 0.454), so it was chosen.
- Time-based split, never random, to avoid future leakage.

## 3. User Interface Design
Not applicable. Command line (`python src/main_yubi.py`) and the function `Engine.estimate(...)`.

## 4. System Architecture & Technical Approach
**Formulation:** spread = traded yield − government yield (FBIL par yield, interpolated to the bond's years left). Price = Σ cash flow / (1 + y)^t, face value 100.
**Model:** RandomForestRegressor (300 trees, `random_state=0`). Inputs: years left, coupon, government yield, bond type, issuer average spread, and a "seen issuer" flag. Training rows use the issuer average with the same day left out, so a row never sees its own answer.
**Range:** split conformal prediction on calibration dates (95th-percentile absolute error). Known issuers use this range. For new issuers, whole companies are hidden in 5 grouped folds and the errors on hidden companies build a separate, wider range.
**Data:** 2,816 real NSE bond trades (Bhavcopy + Security Master) on 17 dates (9 Nov–4 Dec 2026), joined with FBIL government yields.

## 5. Invariants, Concurrency & Edge Conditions
**Invariants (14 automated tests, all pass):** price > 0; p_low ≤ price ≤ p_high; yield range is symmetric; same input gives identical output (predict runs on one thread); higher yield gives lower price; coupon = yield gives par; zero-coupon formula matches; no future dates in training.
**Edge cases tested:** maturity today (returns face value), fractional years, negative or NaN inputs (rejected), unseen issuer (wider range), unknown bond type, extreme input (30 years, 9% base). `estimate` only reads the trained model, so concurrent calls are safe.

## 6. Empirical Benchmarks & Performance Metrics
Test = last 4 dates, 688 rows (train 1,575 rows, calibration 553).
- Yield MAE 0.344 points, RMSE 0.554 (baseline, average spread by bond type: 1.243).
- Price MAE 0.64 (on face value 100).
- Coverage of the 95% range: 92.2% (known issuers 91.9%, 665 rows).
- New issuers: only 23 test rows, MAE 0.616, coverage 100%. Too few rows to trust.
- Range width: 1.57 points (known), 5.87 points (new).
- Speed: 15 ms per estimate, whole script 4.7 s.
- Environment: Python 3.12.4, numpy 2.2.3, pandas 3.1.2, scikit-learn 1.10.0, Windows 11.

**Limits:** coverage is below 95%; only 17 days of data; no credit rating.

## 7. Trade-Off Analysis & Scalability Limits
- Simple model and issuer average: easy to explain, but weak for brand-new issuers.
- Wider range for new issuers: safer but less useful.
- At 10× data: the grouped-fold step (5 model fits) and the per-call pandas work (15 ms) are the bottlenecks. Fix: batch `estimate` for many bonds, cache the issuer table, reduce folds or use a faster boosted model.

## 8. AI Assistance Audit Log
**Tool:** Claude (Anthropic) for code, debugging and explanations.
**Flaws found and fixed:**
1. The first data script picked the wrong column as coupon ("Step up Coupons") and dropped every bond because the rating column was empty, giving 0 rows. I inspected the columns and ISIN overlap, read the coupon from "Issue Name" and removed the rating requirement.
2. `test_deterministic` failed: multi-threaded random forest prediction added numbers in different orders, giving tiny differences. I set one thread at predict time.
3. The first company-risk model gave new issuers only 74% coverage under one shared range. I added the separate range from grouped folds.

