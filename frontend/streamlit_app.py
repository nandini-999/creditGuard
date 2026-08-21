
import streamlit as st
import requests
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# =========================================================
# CONFIG
# =========================================================
API_URL = "http://127.0.0.1:8000"

# Runtime monitoring counters for the current Streamlit session.
if "monitor_total" not in st.session_state:
    st.session_state.monitor_total = 0
if "monitor_fraud" not in st.session_state:
    st.session_state.monitor_fraud = 0
if "monitor_errors" not in st.session_state:
    st.session_state.monitor_errors = 0
if "monitor_times" not in st.session_state:
    st.session_state.monitor_times = []
if "monitor_history" not in st.session_state:
    st.session_state.monitor_history = []

FEATURES = [
    "Time",
    "V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
    "V11","V12","V13","V14","V15","V16","V17","V18","V19","V20",
    "V21","V22","V23","V24","V25","V26","V27","V28",
    "Amount"
]

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]

# =========================================================
# PAGE
# =========================================================
st.set_page_config(
    page_title="Credit Guard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# STYLE
# =========================================================
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}

.hero {
    padding: 30px;
    border-radius: 20px;
    background: linear-gradient(135deg, #111827, #1f2937);
    border: 1px solid #374151;
    margin-bottom: 22px;
}
.hero h1 {margin:0; font-size:42px;}
.hero p {margin:8px 0 0; color:#cbd5e1; font-size:17px;}

.card {
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #374151;
    background: #111827;
}
.safe {
    padding: 28px;
    border-radius: 18px;
    background: linear-gradient(135deg,#064e3b,#065f46);
    border: 1px solid #10b981;
    text-align:center;
}
.fraud {
    padding: 28px;
    border-radius: 18px;
    background: linear-gradient(135deg,#7f1d1d,#991b1b);
    border: 1px solid #ef4444;
    text-align:center;
}
.neutral {
    padding: 20px;
    border-radius: 16px;
    background: #1f2937;
    border: 1px solid #475569;
}
.small {color:#94a3b8; font-size:14px;}
.big-number {font-size:30px; font-weight:700;}
</style>
""", unsafe_allow_html=True)

# =========================================================
# API STATUS
# =========================================================
api_online = False
try:
    r = requests.get(f"{API_URL}/fraud/health", timeout=3)
    api_online = r.status_code == 200
except requests.exceptions.RequestException:
    pass

# =========================================================
# HEADER
# =========================================================
st.markdown("""
<div class="hero">
    <h1>💳 Credit Guard</h1>
    <p>AI-powered credit card fraud detection using PCA features and XGBoost</p>
</div>
""", unsafe_allow_html=True)

if api_online:
    st.success("🟢 Fraud Detection System Online")
else:
    st.error("🔴 Fraud Detection API is offline. Start it with: `uvicorn app:app --reload`")
    st.stop()

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## 🛡️ Credit Guard")
    st.success("System Online")

    st.divider()
    st.markdown("### What this system does")
    st.write(
        "Analyzes credit-card transactions and estimates "
        "the probability that a transaction is fraudulent."
    )

    st.divider()
    st.markdown("### Technology")
    st.write("• XGBoost classifier")
    st.write("• PCA-transformed features")
    st.write("• FastAPI backend")
    st.write("• Streamlit frontend")

    st.divider()
    st.caption("Model inputs: Time + V1–V28 + Amount")

# =========================================================
# NAVIGATION
# =========================================================
page = st.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "🔍 Check Transaction",
        "📂 Batch Analysis",
        "📜 Transaction History",
        "📈 Monitoring",
        "🤖 Model"
    ],
    horizontal=True
)
# =========================================================
# DASHBOARD
# =========================================================
if page == "🏠 Dashboard":

    st.markdown("## Welcome to Credit Guard")
    st.write(
        "Use the application to check individual transactions, "
        "analyze multiple transactions, or inspect the ML model."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="card">
        <div class="big-number">🔍</div>
        <h3>Single Transaction</h3>
        <p class="small">Analyze one transaction and receive a fraud probability.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="card">
        <div class="big-number">📂</div>
        <h3>Batch Analysis</h3>
        <p class="small">Upload a CSV and analyze multiple transactions.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="card">
        <div class="big-number">🤖</div>
        <h3>ML Model</h3>
        <p class="small">View model features, threshold and technical details.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### 🔄 How a transaction is analyzed")

    st.info(
        "Transaction → Input validation → Scaling → XGBoost → "
        "Fraud probability → Risk assessment"
    )

    st.markdown("### 🧠 About V1–V28")

    st.write(
        "V1–V28 are anonymized PCA-derived features from the supplied "
        "credit-card dataset. They are mathematical components rather "
        "than human-readable fields such as merchant or location."
    )

# =========================================================
# SINGLE TRANSACTION
# =========================================================
elif page == "🔍 Check Transaction":

    st.markdown("## 🔍 Check a Transaction")
    st.write(
        "Enter the transaction values used by the trained model. "
        "The technical PCA features are hidden under Advanced Features."
    )

    if "single" not in st.session_state:
        st.session_state.single = {
            "Time": 50000.0,
            "Amount": 100.0,
            **{f"V{i}": 0.0 for i in range(1,29)}
        }

    c1, c2, c3 = st.columns(3)

    with c1:
        if st.button("🧪 Load Demo Transaction", use_container_width=True):
            st.session_state.single = {
                "Time": 50000.0,
                "Amount": 100.0,
                "V1": 0.5, "V2": -0.2, "V3": 0.3, "V4": 0.1,
                "V5": -0.1, "V6": 0.2, "V7": -0.3, "V8": 0.1,
                "V9": -0.2, "V10": 0.2, "V11": -0.1, "V12": 0.3,
                "V13": -0.2, "V14": 0.1, "V15": 0.2, "V16": -0.1,
                "V17": 0.2, "V18": -0.2, "V19": 0.1, "V20": 0.0,
                "V21": 0.1, "V22": -0.1, "V23": 0.0, "V24": 0.1,
                "V25": -0.1, "V26": 0.0, "V27": 0.1, "V28": 0.0
            }
            st.rerun()

    with c2:
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.single = {
                "Time": 0.0, "Amount": 100.0,
                **{f"V{i}": 0.0 for i in range(1,29)}
            }
            st.rerun()

    with c3:
        st.metric("Model", "XGBoost")

    v = st.session_state.single

    st.markdown("### 💳 Basic Transaction Information")

    col1, col2 = st.columns(2)

    with col1:
        time_value = st.number_input(
            "Transaction Time",
            value=float(v["Time"]),
            format="%.6f",
            help="Time value used by the supplied dataset."
        )

    with col2:
        amount_value = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=float(v["Amount"]),
            format="%.2f"
        )

    with st.expander("🧠 Advanced PCA Features (V1–V28)"):
        st.info(
            "These are anonymized PCA components. They are required by "
            "the current model but are not human-readable transaction attributes."
        )

        entered = {}

        for start in range(1, 29, 5):
            cols = st.columns(5)
            for idx, n in enumerate(range(start, min(start+5, 29))):
                with cols[idx]:
                    entered[f"V{n}"] = st.number_input(
                        f"V{n}",
                        value=float(v[f"V{n}"]),
                        format="%.4f",
                        key=f"single_v_{n}"
                    )

    if st.button("🔍 Analyze Transaction", type="primary", use_container_width=True):

        payload = {"Time": time_value, "Amount": amount_value, **entered}

        try:
            with st.spinner("Analyzing transaction..."):
                response = requests.post(
                    f"{API_URL}/fraud/predict",
                    json=payload,
                    timeout=10
                )

            elapsed_ms = (response.elapsed.total_seconds() * 1000)

            if response.status_code != 200:
                st.session_state.monitor_errors += 1
                st.error(f"API Error {response.status_code}: {response.text}")
            else:
                result = response.json()
                probability = float(result["fraud_probability"])

                st.session_state.monitor_total += 1
                st.session_state.monitor_times.append(elapsed_ms)
                if result["prediction"] == 1:
                    st.session_state.monitor_fraud += 1

                st.session_state.monitor_history.insert(0, {
                    "Type": "Single",
                    "Amount": amount_value,
                    "Decision": result["result"],
                    "Fraud Probability (%)": float(result["fraud_probability_percent"]),
                    "Risk": result["risk_level"],
                    "Response (ms)": round(elapsed_ms, 2),
                })
                st.session_state.monitor_history = st.session_state.monitor_history[:50]
                percent = float(result["fraud_probability_percent"])

                st.divider()
                st.markdown("## 🛡️ Risk Assessment")

                if result["prediction"] == 1:
                    st.markdown(
                        f"""
                        <div class="fraud">
                            <h1>🚨 Potential Fraud Detected</h1>
                            <h3>Risk Level: {result["risk_level"]}</h3>
                        </div>
                        """, unsafe_allow_html=True
                    )
                    st.warning(
                        "The model considers this transaction potentially fraudulent. "
                        "A real-world system could send it for additional verification."
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="safe">
                            <h1>✅ Transaction Appears Safe</h1>
                            <h3>Risk Level: {result["risk_level"]}</h3>
                        </div>
                        """, unsafe_allow_html=True
                    )
                    st.success(
                        "The model currently considers this transaction low risk."
                    )

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Decision", result["result"])
                with c2:
                    st.metric("Fraud Probability", f"{percent:.2f}%")
                with c3:
                    st.metric("Risk Level", result["risk_level"])

                st.markdown("### 📊 Fraud Risk Score")
                st.progress(min(max(probability, 0), 1))
                st.caption(
                    f"Model probability: {percent:.4f}% | "
                    f"Decision threshold: {result.get('threshold', 0.5)}"
                )

        except requests.exceptions.RequestException as e:
            st.error(f"Could not connect to FastAPI: {e}")

# =========================================================
# BATCH ANALYSIS
# =========================================================
elif page == "📂 Batch Analysis":

    st.markdown("## 📂 Batch Fraud Analysis")

    st.write(
        "Upload a CSV containing PCA-transformed credit-card "
        "transactions. The system will analyze multiple transactions "
        "at once using the XGBoost fraud detection model."
    )

    # -----------------------------------------------------
    # Information
    # -----------------------------------------------------

    st.info(
        "💡 Required columns: Time, V1–V28 and Amount. "
        "The Class column is optional and is used only for evaluation."
    )

    uploaded = st.file_uploader(
        "📁 Upload Transaction CSV",
        type=["csv"],
        help="CSV must contain Time, V1–V28 and Amount."
    )

    if uploaded is not None:

        try:

            df = pd.read_csv(uploaded)

            # -------------------------------------------------
            # Validate columns
            # -------------------------------------------------

            missing = [
                feature
                for feature in FEATURES
                if feature not in df.columns
            ]

            if missing:

                st.error(
                    "❌ Your CSV is missing required columns:"
                )

                st.code(
                    ", ".join(missing)
                )

                st.stop()

            # -------------------------------------------------
            # Check numeric data
            # -------------------------------------------------

            numeric_columns = FEATURES

            for column in numeric_columns:

                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

            invalid_rows = df[FEATURES].isna().any(axis=1).sum()

            if invalid_rows > 0:

                st.warning(
                    f"⚠️ {invalid_rows} rows contain invalid "
                    "or missing numeric values."
                )

                df = df.dropna(
                    subset=FEATURES
                ).reset_index(drop=True)

            if len(df) == 0:

                st.error(
                    "❌ No valid transactions found in the CSV."
                )

                st.stop()

            # -------------------------------------------------
            # Dataset information
            # -------------------------------------------------

            has_class = "Class" in df.columns

            st.markdown("### 📊 Dataset Overview")

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                st.metric(
                    "Transactions",
                    f"{len(df):,}"
                )

            with c2:
                st.metric(
                    "Features",
                    "30"
                )

            with c3:
                st.metric(
                    "PCA Features",
                    "28"
                )

            with c4:
                st.metric(
                    "Labels",
                    "Available" if has_class else "Not Available"
                )

            # -------------------------------------------------
            # Dataset class information
            # -------------------------------------------------

            if has_class:

                fraud_count = int(
                    (df["Class"] == 1).sum()
                )

                legitimate_count = int(
                    (df["Class"] == 0).sum()
                )

                st.info(
                    f"📌 Dataset contains "
                    f"**{legitimate_count:,} legitimate** and "
                    f"**{fraud_count:,} fraud** transactions."
                )

            # -------------------------------------------------
            # Preview
            # -------------------------------------------------

            with st.expander("👀 Preview Uploaded Dataset"):

                st.dataframe(
                    df.head(10),
                    use_container_width=True,
                    hide_index=True
                )

            # -------------------------------------------------
            # Analysis options
            # -------------------------------------------------

            st.markdown("### ⚙️ Analysis Settings")

            if has_class:

                mode = st.selectbox(
                    "Select transactions to analyze",
                    [
                        "Balanced Sample",
                        "Random Sample",
                        "Fraud Cases Only",
                        "Legitimate Cases Only",
                        "All Transactions"
                    ]
                )

                if mode == "Balanced Sample":

                    available = min(
                        int((df["Class"] == 0).sum()),
                        int((df["Class"] == 1).sum()),
                        250
                    )

                    if available < 1:

                        st.error(
                            "Balanced sampling requires both "
                            "fraud and legitimate transactions."
                        )

                        st.stop()

                    each = st.slider(
                        "Transactions from each class",
                        min_value=1,
                        max_value=available,
                        value=min(10, available)
                    )

                elif mode == "All Transactions":

                    if len(df) > 500:

                        st.warning(
                            "⚠️ The demo API accepts a maximum "
                            "of 500 transactions per batch. "
                            "A random 500-row sample will be used."
                        )

                else:

                    max_rows = min(
                        len(df),
                        500
                    )

                    n = st.slider(
                        "Number of transactions",
                        min_value=1,
                        max_value=max_rows,
                        value=min(20, max_rows)
                    )

            else:

                mode = "Random Sample"

                max_rows = min(
                    len(df),
                    500
                )

                n = st.slider(
                    "Number of transactions",
                    min_value=1,
                    max_value=max_rows,
                    value=min(20, max_rows)
                )

            # -------------------------------------------------
            # Run Analysis
            # -------------------------------------------------

            if st.button(
                "🚀 Analyze Transactions",
                type="primary",
                use_container_width=True
            ):

                # ---------------------------------------------
                # Select data
                # ---------------------------------------------

                if has_class and mode == "Balanced Sample":

                    legitimate = df[
                        df["Class"] == 0
                    ].sample(
                        n=each,
                        random_state=42
                    )

                    fraud = df[
                        df["Class"] == 1
                    ].sample(
                        n=each,
                        random_state=42
                    )

                    work = pd.concat(
                        [
                            legitimate,
                            fraud
                        ]
                    ).sample(
                        frac=1,
                        random_state=42
                    ).reset_index(drop=True)

                elif has_class and mode == "Fraud Cases Only":

                    work = df[
                        df["Class"] == 1
                    ].sample(
                        n=min(
                            n,
                            int((df["Class"] == 1).sum())
                        ),
                        random_state=42
                    ).reset_index(drop=True)

                elif has_class and mode == "Legitimate Cases Only":

                    work = df[
                        df["Class"] == 0
                    ].sample(
                        n=min(
                            n,
                            int((df["Class"] == 0).sum())
                        ),
                        random_state=42
                    ).reset_index(drop=True)

                elif has_class and mode == "All Transactions":

                    work = df.sample(
                        n=min(len(df), 500),
                        random_state=42
                    ).reset_index(drop=True)

                else:

                    work = df.sample(
                        n=n,              
                    ).reset_index(drop=True)

                # ---------------------------------------------
                # Create API payload
                # ---------------------------------------------

                transactions = []

                for _, row in work.iterrows():

                    transaction = {
                        feature: float(row[feature])
                        for feature in FEATURES
                    }

                    transactions.append(
                        transaction
                    )

                # ---------------------------------------------
                # Send ONE batch request
                # ---------------------------------------------

                try:

                    with st.spinner(
                        f"🔍 Analyzing {len(transactions)} "
                        "transactions..."
                    ):

                        response = requests.post(
                            f"{API_URL}/fraud/predict-batch",
                            json=transactions,
                            timeout=60
                        )

                    if response.status_code != 200:

                        st.error(
                            f"❌ API Error "
                            f"{response.status_code}: "
                            f"{response.text}"
                        )

                        st.stop()

                    api_result = response.json()

                    predictions = api_result["results"]

                    # -----------------------------------------
                    # Combine predictions with original data
                    # -----------------------------------------

                    results = work.copy()

                    results["Predicted Class"] = [
                        int(result["prediction"])
                        for result in predictions
                    ]

                    results["Fraud Probability (%)"] = [
                        float(
                            result[
                                "fraud_probability_percent"
                            ]
                        )
                        for result in predictions
                    ]

                    results["Risk Level"] = [
                        result["risk_level"]
                        for result in predictions
                    ]

                    results["Prediction"] = [
                        result["result"]
                        for result in predictions
                    ]

                    # -----------------------------------------
                    # Save results
                    # -----------------------------------------

                    st.session_state.batch = results

                    st.session_state.batch_has_class = has_class

                    # -----------------------------------------
                    # Monitoring
                    # -----------------------------------------

                    fraud_detected = int(
                        (
                            results["Predicted Class"] == 1
                        ).sum()
                    )

                    st.session_state.monitor_total += len(results)

                    st.session_state.monitor_fraud += fraud_detected

                    st.success(
                        f"✅ Analysis completed for "
                        f"**{len(results)} transactions**."
                    )

                except requests.exceptions.RequestException as e:

                    st.error(
                        f"❌ Could not connect to FastAPI: {e}"
                    )

        except Exception as e:

            st.error(
                f"❌ Could not process the CSV: {e}"
            )

    # =====================================================
    # DISPLAY RESULTS
    # =====================================================

    if "batch" in st.session_state:

        results = st.session_state.batch

        has_class = st.session_state.batch_has_class

        st.divider()

        st.markdown(
            "## 📊 Fraud Detection Dashboard"
        )

        # -------------------------------------------------
        # Summary metrics
        # -------------------------------------------------

        total = len(results)

        fraud_pred = int(
            (
                results["Predicted Class"] == 1
            ).sum()
        )

        legitimate_pred = int(
            (
                results["Predicted Class"] == 0
            ).sum()
        )

        fraud_rate = (
            fraud_pred / total * 100
            if total > 0
            else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            st.metric(
                "💳 Transactions",
                f"{total:,}"
            )

        with c2:

            st.metric(
                "🚨 Fraud Detected",
                f"{fraud_pred:,}"
            )

        with c3:

            st.metric(
                "✅ Legitimate",
                f"{legitimate_pred:,}"
            )

        with c4:

            st.metric(
                "📈 Fraud Rate",
                f"{fraud_rate:.2f}%"
            )

        # -------------------------------------------------
        # Fraud distribution
        # -------------------------------------------------

        st.markdown("### 📊 Fraud Distribution")

        distribution = pd.DataFrame(
            {
                "Status": [
                    "Legitimate",
                    "Fraud"
                ],
                "Transactions": [
                    legitimate_pred,
                    fraud_pred
                ]
            }
        )

        st.bar_chart(
            distribution.set_index("Status")
        )

        # -------------------------------------------------
        # Model evaluation
        # -------------------------------------------------

        if has_class:

            y_true = results[
                "Class"
            ].astype(int)

            y_pred = results[
                "Predicted Class"
            ].astype(int)

            accuracy = accuracy_score(
                y_true,
                y_pred
            )

            precision = precision_score(
                y_true,
                y_pred,
                zero_division=0
            )

            recall = recall_score(
                y_true,
                y_pred,
                zero_division=0
            )

            f1 = f1_score(
                y_true,
                y_pred,
                zero_division=0
            )

            st.markdown(
                "### 🎯 Model Performance"
            )

            m1, m2, m3, m4 = st.columns(4)

            with m1:
                st.metric(
                    "Accuracy",
                    f"{accuracy * 100:.2f}%"
                )

            with m2:
                st.metric(
                    "Precision",
                    f"{precision * 100:.2f}%"
                )

            with m3:
                st.metric(
                    "Recall",
                    f"{recall * 100:.2f}%"
                )

            with m4:
                st.metric(
                    "F1 Score",
                    f"{f1 * 100:.2f}%"
                )

            st.caption(
                "These metrics compare the model prediction "
                "with the Class label already present in the dataset."
            )

            # -------------------------------------------------
            # Confusion matrix
            # -------------------------------------------------

            st.markdown(
                "### 🔢 Confusion Matrix"
            )

            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=[0, 1]
            )

            cm_df = pd.DataFrame(
                cm,
                index=[
                    "Actual Legitimate",
                    "Actual Fraud"
                ],
                columns=[
                    "Predicted Legitimate",
                    "Predicted Fraud"
                ]
            )

            st.dataframe(
                cm_df,
                use_container_width=True
            )

        # -------------------------------------------------
        # High risk transactions
        # -------------------------------------------------

        st.markdown(
            "### 🚨 High-Risk Transactions"
        )

        high_risk = results[
            results["Risk Level"]
            .astype(str)
            .str.upper()
            .isin(["HIGH", "CRITICAL"])
        ]

        if len(high_risk) > 0:

            st.error(
                f"🚨 {len(high_risk)} high-risk "
                "transaction(s) detected."
            )

            display_columns = [
                "Time",
                "Amount"
            ]

            if has_class:
                display_columns.append(
                    "Class"
                )

            display_columns += [
                "Predicted Class",
                "Fraud Probability (%)",
                "Risk Level",
                "Prediction"
            ]

            st.dataframe(
                high_risk[
                    display_columns
                ],
                use_container_width=True,
                hide_index=True
            )

        else:

            st.success(
                "✅ No high-risk transactions detected "
                "in this analysis."
            )

        # -------------------------------------------------
        # All results
        # -------------------------------------------------

        with st.expander(
            "📋 View All Transaction Results"
        ):

            display_columns = [
                "Time",
                "Amount"
            ]

            if has_class:
                display_columns.append(
                    "Class"
                )

            display_columns += [
                "Predicted Class",
                "Fraud Probability (%)",
                "Risk Level",
                "Prediction"
            ]

            st.dataframe(
                results[
                    display_columns
                ],
                use_container_width=True,
                hide_index=True
            )

        # -------------------------------------------------
        # Download
        # -------------------------------------------------

        st.markdown(
            "### 💾 Export Results"
        )

        download = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Fraud Analysis Report",
            data=download,
            file_name="fraud_detection_results.csv",
            mime="text/csv",
            use_container_width=True
        )

# =========================================================
# TRANSACTION HISTORY
# =========================================================
elif page == "📜 Transaction History":

    st.markdown("## 📜 Transaction History")

    st.write(
        "View previously analyzed transactions stored by "
        "the fraud detection system."
    )

    try:

        with st.spinner("Loading transaction history..."):

            response = requests.get(
                f"{API_URL}/fraud/history",
                timeout=5
            )

        if response.status_code != 200:

            st.error(
                f"Unable to load history: {response.text}"
            )

        else:

            data = response.json()

            transactions = data.get(
                "transactions",
                []
            )

            # ---------------------------------------------
            # No transactions
            # ---------------------------------------------

            if not transactions:

                st.info(
                    "📭 No transactions have been analyzed yet."
                )

            else:

                history_df = pd.DataFrame(
                    transactions
                )

                # -----------------------------------------
                # Summary
                # -----------------------------------------

                total = len(history_df)

                fraud_count = int(
                    (
                        history_df["prediction"] == 1
                    ).sum()
                )

                legitimate_count = int(
                    (
                        history_df["prediction"] == 0
                    ).sum()
                )

                fraud_rate = (
                    fraud_count / total * 100
                    if total > 0
                    else 0
                )

                st.markdown(
                    "### 📊 History Summary"
                )

                c1, c2, c3, c4 = st.columns(4)

                with c1:

                    st.metric(
                        "Total Transactions",
                        f"{total:,}"
                    )

                with c2:

                    st.metric(
                        "🚨 Fraud",
                        f"{fraud_count:,}"
                    )

                with c3:

                    st.metric(
                        "✅ Legitimate",
                        f"{legitimate_count:,}"
                    )

                with c4:

                    st.metric(
                        "Fraud Rate",
                        f"{fraud_rate:.2f}%"
                    )

                st.divider()

                # -----------------------------------------
                # Filters
                # -----------------------------------------

                st.markdown(
                    "### 🔎 Filter Transactions"
                )

                f1, f2 = st.columns(2)

                with f1:

                    risk_filter = st.multiselect(
                        "Risk Level",
                        options=sorted(
                            history_df[
                                "risk_level"
                            ]
                            .dropna()
                            .unique()
                            .tolist()
                        ),
                        default=[]
                    )

                with f2:

                    result_filter = st.multiselect(
                        "Prediction",
                        options=sorted(
                            history_df[
                                "result"
                            ]
                            .dropna()
                            .unique()
                            .tolist()
                        ),
                        default=[]
                    )

                filtered = history_df.copy()

                if risk_filter:

                    filtered = filtered[
                        filtered[
                            "risk_level"
                        ].isin(risk_filter)
                    ]

                if result_filter:

                    filtered = filtered[
                        filtered[
                            "result"
                        ].isin(result_filter)
                    ]

                st.write(
                    f"Showing **{len(filtered)}** "
                    f"of **{total}** transactions."
                )

                # -----------------------------------------
                # Display table
                # -----------------------------------------

                display_columns = [
                    "id",
                    "time",
                    "amount",
                    "prediction",
                    "fraud_probability",
                    "risk_level",
                    "result",
                    "created_at"
                ]

                display_df = filtered[
                    display_columns
                ].copy()

                display_df = display_df.rename(
                    columns={
                        "id": "ID",
                        "time": "Time",
                        "amount": "Amount",
                        "prediction": "Prediction",
                        "fraud_probability":
                            "Fraud Probability",
                        "risk_level": "Risk Level",
                        "result": "Result",
                        "created_at": "Analyzed At"
                    }
                )

                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True
                )

                # -----------------------------------------
                # High-risk transactions
                # -----------------------------------------

                high_risk = filtered[
                    filtered[
                        "risk_level"
                    ]
                    .astype(str)
                    .str.upper()
                    .isin(
                        ["HIGH", "CRITICAL"]
                    )
                ]

                if len(high_risk) > 0:

                    st.markdown(
                        "### 🚨 High-Risk Activity"
                    )

                    st.warning(
                        f"{len(high_risk)} high-risk "
                        "transaction(s) found."
                    )

                    st.dataframe(
                        high_risk[
                            [
                                "id",
                                "time",
                                "amount",
                                "fraud_probability",
                                "risk_level",
                                "result"
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                # -----------------------------------------
                # Download history
                # -----------------------------------------

                st.markdown(
                    "### 💾 Export History"
                )

                history_csv = filtered.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "⬇️ Download Transaction History",
                    data=history_csv,
                    file_name="transaction_history.csv",
                    mime="text/csv",
                    use_container_width=True
                )

    except requests.exceptions.RequestException:

        st.error(
            "🔴 Could not connect to the Fraud Detection API."
        )

    except Exception as e:

        st.error(
            f"Unable to load transaction history: {e}"
        )
# =========================================================
# MONITORING
# =========================================================
elif page == "📈 Monitoring":

    st.markdown("## 📈 System Monitoring")
    st.write(
        "Operational view of the fraud-detection application during "
        "the current Streamlit session."
    )

    # Live API health check
    health_start = __import__("time").perf_counter()
    try:
        health_response = requests.get(
            f"{API_URL}/fraud/health",
            timeout=3
        )
        health_ms = (__import__("time").perf_counter() - health_start) * 1000
        api_ok = health_response.status_code == 200
    except requests.exceptions.RequestException:
        health_ms = None
        api_ok = False

    total = st.session_state.monitor_total
    fraud = st.session_state.monitor_fraud
    errors = st.session_state.monitor_errors
    avg_ms = (
        sum(st.session_state.monitor_times) /
        len(st.session_state.monitor_times)
        if st.session_state.monitor_times else None
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "API Status",
            "🟢 ONLINE" if api_ok else "🔴 OFFLINE"
        )

    with c2:
        st.metric(
            "Transactions",
            f"{total:,}"
        )

    with c3:
        st.metric(
            "Fraud Alerts",
            f"{fraud:,}"
        )

    with c4:
        st.metric(
            "Errors",
            f"{errors:,}"
        )

    st.divider()

    st.markdown("### ⚡ Performance")

    p1, p2 = st.columns(2)

    with p1:
        if avg_ms is not None:
            st.metric(
                "Average Prediction Response",
                f"{avg_ms:.2f} ms"
            )
        else:
            st.metric(
                "Average Prediction Response",
                "No data yet"
            )

    with p2:
        if health_ms is not None:
            st.metric(
                "Current Health Check",
                f"{health_ms:.2f} ms"
            )
        else:
            st.metric(
                "Current Health Check",
                "Unavailable"
            )

    st.info(
        "Response time is measured by the Streamlit client for completed "
        "single-transaction API requests. It is end-to-end request time, "
        "not pure XGBoost inference time."
    )

    st.markdown("### 🚨 Fraud Activity")

    if total > 0:
        fraud_rate = fraud / total * 100
        st.metric(
            "Detected Fraud Rate",
            f"{fraud_rate:.2f}%"
        )
        st.progress(min(fraud_rate / 100, 1.0))
    else:
        st.info(
            "No transactions have been analyzed in this session yet. "
            "Run a transaction from Check Transaction to populate monitoring."
        )

    st.divider()

    st.markdown("### 🧾 Recent Prediction Activity")

    if st.session_state.monitor_history:
        history_df = pd.DataFrame(
            st.session_state.monitor_history
        )
        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No prediction activity recorded yet.")

    st.divider()

    if st.button(
        "🗑️ Reset Session Monitoring",
        use_container_width=True
    ):
        st.session_state.monitor_total = 0
        st.session_state.monitor_fraud = 0
        st.session_state.monitor_errors = 0
        st.session_state.monitor_times = []
        st.session_state.monitor_history = []
        st.rerun()

# =========================================================
# MODEL
# =========================================================
else:

    st.markdown("## 🤖 Model Information")

    try:
        response = requests.get(
            f"{API_URL}/model-info",
            timeout=5
        )

        if response.status_code == 200:

            info = response.json()

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric("Model", info["model"])

            with c2:
                st.metric(
                    "Input Features",
                    info["number_of_features"]
                )

            with c3:
                st.metric(
                    "Threshold",
                    info["threshold"]
                )

            st.divider()

            st.markdown("### 🧠 Features Used by the Model")

            st.dataframe(
                pd.DataFrame({"Feature": info["features"]}),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### ℹ️ What are V1–V28?")

            st.write(
                "V1–V28 are anonymized Principal Component Analysis (PCA) "
                "features supplied by the credit-card fraud dataset. "
                "They represent transformed statistical patterns in the "
                "original transaction data."
            )

            st.markdown("### 🔄 Prediction Pipeline")

            st.code(
                "Transaction\n"
                "   ↓\n"
                "Input validation\n"
                "   ↓\n"
                "Feature scaling\n"
                "   ↓\n"
                "XGBoost classifier\n"
                "   ↓\n"
                "Fraud probability\n"
                "   ↓\n"
                "Threshold-based decision\n"
                "   ↓\n"
                "Risk assessment"
            )

        else:
            st.error(response.text)

    except Exception as e:
        st.error(f"Unable to load model information: {e}")