import sys
import os
import streamlit as st

# Allow importing from src/
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
import main_yubi

st.set_page_config(page_title="Bond Fair Price Estimator", layout="centered")

# Load data & train on oldest 14 dates, calibrate on newest 3 dates
@st.cache_resource
def load_engine_and_stats():
    df = main_yubi.load_data()
    orig_split = main_yubi.split_by_time

    def live_split(d):
        dates = sorted(d["date"].unique())
        train_d, calib_d = dates[:-3], dates[-3:]
        return (
            d[d.date.isin(train_d)].copy(),
            d[d.date.isin(calib_d)].copy(),
            d.iloc[0:0].copy(),
        )

    main_yubi.split_by_time = live_split
    try:
        eng = main_yubi.Engine(df)
    finally:
        main_yubi.split_by_time = orig_split

    dates = sorted(df["date"].unique())
    stats = {
        "start_date": dates[0],
        "end_date": dates[-1],
        "total_dates": len(dates),
        "train_dates": eng.train["date"].nunique(),
        "calib_dates": eng.calib["date"].nunique(),
        "total_companies": df["issuer"].nunique(),
        "train_companies": eng.train["issuer"].nunique(),
    }
    return eng, stats

with st.spinner("Training model on 14 dates and calibrating on 3 newest dates..."):
    eng, stats = load_engine_and_stats()

known_issuers = sorted(eng.train["issuer"].dropna().unique().tolist())
sectypes = sorted(eng.train["sectype"].dropna().unique().tolist())

st.title("Bond Fair Price Estimator")
st.caption(
    f"Trained on {stats['train_dates']} dates ({stats['train_companies']} companies) | "
    f"Calibrated on {stats['calib_dates']} newest dates"
)

tab1, tab2 = st.tabs(["Price Estimator", "About Data & Model"])

# =====================================================================
# TAB 1: PRICE ESTIMATOR
# =====================================================================
with tab1:
    st.write("Enter your bond details to get the fair price and 95% confidence interval.")

    issuer_choice = st.selectbox("Company Name (Issuer)", ["Other / New Company"] + known_issuers)
    if issuer_choice == "Other / New Company":
        issuer = st.text_input("Enter company name (optional)", value="NEW COMPANY")
    else:
        issuer = issuer_choice

    sectype = st.selectbox("Bond Type (sectype)", sectypes)
    coupon = st.number_input("Coupon Rate (%) [fixed yearly interest]", min_value=0.0, max_value=30.0, value=8.0, step=0.1)
    years_left = st.number_input("Years Left to Maturity [years until payback]", min_value=0.1, max_value=50.0, value=3.0, step=0.5)
    gsec = st.number_input("Today's Government Rate (%)", min_value=0.0, max_value=25.0, value=6.8, step=0.1)

    if st.button("Get Fair Price"):
        res = eng.estimate(sectype=sectype, years_left=years_left, gsec=gsec, coupon=coupon, issuer=issuer)

        st.subheader("Suggested Price (for ₹100 face value)")
        col1, col2, col3 = st.columns(3)
        col1.metric("Low End (95% range)", f"₹{res['p_low']:.2f}")
        col2.metric("Fair Price (Point Estimate)", f"₹{res['price']:.2f}")
        col3.metric("High End (95% range)", f"₹{res['p_high']:.2f}")

        st.write(
            f"**Expected Yield** (yearly return): **{res['predicted_yield']:.2f}%** "
            f"(95% range: {res['y_low']:.2f}% to {res['y_high']:.2f}%)"
        )

        if res["issuer_known"]:
            st.success("Known company: using tighter 95% price range.")
        else:
            st.warning("New company (not in training data): using wider 95% price range.")

        st.info(
            f"Tip: Start by listing at ₹{res['price']:.2f}. If it sells quickly and you have another bond "
            f"of the same type, you can test a higher price toward ₹{res['p_high']:.2f}. "
            f"If no buyer agrees, lower toward ₹{res['p_low']:.2f}."
        )

# =====================================================================
# TAB 2: ABOUT DATA & MODEL
# =====================================================================
with tab2:
    st.markdown(
        f"""
        <style>
          .info-card {{
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 20px 22px;
            margin-bottom: 18px;
            color: #0f172a;
          }}
          .info-card h3 {{
            font-size: 1.15rem;
            margin-top: 0;
            margin-bottom: 12px;
            padding-bottom: 6px;
            border-bottom: 2px solid #eff6ff;
            color: #0f172a;
          }}
          .info-card h4 {{
            font-size: 0.98rem;
            margin-top: 12px;
            margin-bottom: 6px;
            color: #1d4ed8;
          }}
          .info-card p, .info-card li {{
            font-size: 0.94rem;
            color: #334155;
            line-height: 1.6;
          }}
          .pill-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 12px;
          }}
          .pill {{
            background: #eff6ff;
            color: #1d4ed8;
            font-size: 0.88rem;
            font-weight: 600;
            padding: 6px 12px;
            border-radius: 999px;
          }}
          .ex-box {{
            background: #eff6ff;
            border-left: 4px solid #1d4ed8;
            border-radius: 8px;
            padding: 14px 16px;
            margin-top: 12px;
          }}
          .hp-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
            font-size: 0.9rem;
          }}
          .hp-table th, .hp-table td {{
            text-align: left;
            padding: 8px 10px;
            border-bottom: 1px solid #e2e8f0;
          }}
          .hp-table th {{
            background: #f8fafc;
            color: #0f172a;
          }}
          .hp-table td {{
            color: #334155;
          }}
        </style>

        <!-- 1. DATA SOURCES -->
        <div class="info-card">
          <h3>1. Where the Data Came From</h3>
          <h4>NSE (National Stock Exchange of India)</h4>
          <ul>
            <li><strong>Website:</strong> nseindia.com</li>
            <li><strong>Where inside the website:</strong> Debt Market Reports &rarr; Corporate Bonds Daily Reports (daily trade files) and Corporate Bond Security Master (bond details file).</li>
            <li><strong>What we took:</strong> Trade Date, ISIN (unique 12-character bond ID), Company Name (Issuer), Bond Type (<code>sectype</code>), Coupon (fixed yearly interest rate), Years Left to Maturity, and Actual Yield (yearly return at which the bond traded).</li>
          </ul>
          <h4>FBIL (Financial Benchmarks India)</h4>
          <ul>
            <li><strong>Website:</strong> fbil.org.in</li>
            <li><strong>Where inside the website:</strong> Fixed Income Securities &rarr; G-Sec Valuation / Par Yield Archives &rarr; <em>Par Yield</em> sheet inside each daily Excel file.</li>
            <li><strong>What we took:</strong> Tenor (time length in years) and Government Bond Base Rate (<code>gsec_pct</code>), matched to each corporate bond's exact date and years left.</li>
          </ul>
        </div>

        <!-- 2. DATES, COMPANIES & BOND TYPES -->
        <div class="info-card">
          <h3>2. Dates, Companies &amp; Bond Types Used</h3>
          <div class="pill-row">
            <span class="pill">Dates: {stats['start_date']} to {stats['end_date']} ({stats['total_dates']} trading days)</span>
            <span class="pill">Total Companies: {stats['total_companies']} ({stats['train_companies']} in training)</span>
          </div>
          <h4>Types of Bonds the Model Was Trained On (NSE Codes)</h4>
          <ul>
            <li><strong>DB (Debenture):</strong> Standard corporate bond issued by a company.</li>
            <li><strong>AT (Additional Tier 1):</strong> Riskier bank/finance bonds, often perpetual (no fixed end date) and subordinated (paid back after regular bondholders if the company fails).</li>
            <li><strong>SD (Securitized Debt):</strong> Bonds backed by a bundle of loans (like home or car loans).</li>
            <li><strong>PT (Pass Through Certificate):</strong> Bonds where loan repayments are passed straight through to investors.</li>
            <li><strong>Other NSE Categories (PZ, PF, BB, ID, DC, DM, VD, MT, IF, CT):</strong> Specialized corporate bonds such as zero-coupon (no yearly interest), floating-rate, or infrastructure bonds.</li>
          </ul>
        </div>

        <!-- 3. KEY TERMS WITH EXAMPLE -->
        <div class="info-card">
          <h3>3. Simple Meaning of Key Terms (With Example)</h3>
          <ul>
            <li><strong>Point Estimate (Fair Value):</strong> The single best guess for what a bond should sell for today.</li>
            <li><strong>Confidence Interval (95% Safe Range):</strong> A low-to-high price range where the true market price is expected to fall 95% of the time.</li>
            <li><strong>Coupon:</strong> The fixed yearly interest percentage printed on the bond.</li>
            <li><strong>Yield (Yearly Return):</strong> The total yearly return a buyer earns if they buy the bond at today's price and hold it until the end.</li>
            <li><strong>Spread:</strong> The extra yearly interest a company bond pays above a safe government bond of the same time length.</li>
          </ul>
          <div class="ex-box">
            <p><strong>Small Example:</strong> Suppose you hold a company bond with <strong>3 years left</strong>, an <strong>8.0% Coupon</strong>, and today's 3-year Government Rate is <strong>6.8%</strong>.</p>
            <p style="margin-top:6px;">
              If the model predicts a <strong>Point Estimate</strong> yield of <strong>8.73%</strong> (Spread = 1.93%), the fair price is <strong>₹98.15</strong> per ₹100 face value, with a <strong>95% Confidence Interval</strong> of <strong>₹96.21 to ₹100.15</strong>.
            </p>
          </div>
        </div>

        <!-- 4. HOW TO USE FOR SELLING -->
        <div class="info-card">
          <h3>4. How to Use Fair Value When Selling a Bond</h3>
          <ul>
            <li><strong>Start at the Point Estimate:</strong> When listing your bond on a bond trading platform, start by setting your selling price near the <strong>Point Estimate</strong> (fair value).</li>
            <li><strong>Adjust on Future Sales:</strong> If your bond gets sold and you own another bond of the same type, you can increase your asking price above the Point Estimate to check if buyers will pay more.</li>
            <li><strong>Stay Inside the Confidence Interval:</strong> Keeping your price inside the <strong>95% Confidence Interval</strong> helps keep your quote realistic so buyers are still willing to trade.</li>
          </ul>
        </div>

        <!-- 5. ML MODEL, DATA SPLIT & HYPERPARAMETERS -->
        <div class="info-card">
          <h3>5. Machine Learning Model &amp; Settings</h3>
          <ul>
            <li><strong>Model for Average (Point Estimate):</strong> <strong>Random Forest Regressor</strong> (builds many decision trees and averages their predictions to guess the bond's spread).</li>
            <li><strong>Method for Confidence Interval:</strong> <strong>Split Conformal Prediction</strong> (checks the model's real errors on separate held-out dates to build an honest 95% low-to-high range).</li>
          </ul>
          <h4>How the Data Was Split</h4>
          <ul>
            <li><strong>Training Data (Oldest {stats['train_dates']} dates):</strong> Used to teach the Random Forest model and calculate each company's average spread.</li>
            <li><strong>Calibration Data (Newest {stats['calib_dates']} dates):</strong> Kept separate from training and used only to measure real prediction errors and set the width of the 95% Confidence Interval.</li>
          </ul>
          <h4>Hyperparameters (Model Settings Chosen Before Training)</h4>
          <table class="hp-table">
            <thead>
              <tr>
                <th>Setting</th>
                <th>Value</th>
                <th>Simple Meaning</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><code>n_estimators</code></td>
                <td>300</td>
                <td>Number of decision trees averaged together.</td>
              </tr>
              <tr>
                <td><code>min_samples_leaf</code></td>
                <td>3</td>
                <td>Minimum trades required in each tree endpoint (prevents memorizing noise).</td>
              </tr>
              <tr>
                <td><code>random_state</code></td>
                <td>0</td>
                <td>Fixed seed so the model gives the exact same output every time.</td>
              </tr>
              <tr>
                <td><code>CONF</code></td>
                <td>0.95</td>
                <td>Target coverage (95% Confidence Interval).</td>
              </tr>
              <tr>
                <td><code>folds</code> (GroupKFold)</td>
                <td>5</td>
                <td>Number of company groups hidden during training to size the wider range for new companies.</td>
              </tr>
            </tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )