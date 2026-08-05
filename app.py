"""
app.py — Breast Cancer Survival Prediction Dashboard
Sidebar-navigation, multi-page style dashboard (Home / Make Prediction /
Model Performance / Feature Analysis / Documentation), built to match a
dark, card-based dashboard layout.

Run locally:
    streamlit run app.py
"""

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Breast Cancer Survival Prediction",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global styling — dark cards, gradient banner, sidebar nav look
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #6d28d9 0%, #db2777 100%);
        padding: 2.2rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
    }
    .hero-banner h1 { margin: 0; color: white; font-size: 2rem; }
    .hero-banner p { margin: 0.4rem 0 0 0; color: #f3e8ff; font-size: 1rem; }

    .card {
        background: #161a23;
        border: 1px solid #262b38;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
    }
    .card h3 { margin-top: 0; }

    .status-banner {
        background: #052e1c;
        border: 1px solid #14532d;
        color: #86efac;
        padding: 0.6rem 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        font-size: 0.9rem;
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid #262b38;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Load model artifacts (cached so they only load once per server instance)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.joblib")
    encoder = joblib.load("encoder.joblib")
    scaler = joblib.load("scaler.joblib")
    label_encoder = joblib.load("label_encoder.joblib")
    feature_columns = joblib.load("feature_columns.joblib")
    metadata = joblib.load("metadata.joblib")
    explainer = shap.TreeExplainer(model)
    return model, encoder, scaler, label_encoder, feature_columns, metadata, explainer


@st.cache_data
def load_test_sample(_encoder, _scaler, cat_cols, num_cols, feature_columns, n=150):
    """A small preprocessed sample used for global SHAP plots on the Feature Analysis page."""
    df = pd.read_csv("Breast_Cancer.csv").drop_duplicates()
    sample = df.drop(columns=["Status"]).sample(n=min(n, len(df)), random_state=42)
    sample_cat = pd.DataFrame(
        _encoder.transform(sample[cat_cols]),
        columns=_encoder.get_feature_names_out(cat_cols),
        index=sample.index,
    )
    sample_encoded = pd.concat([sample[num_cols], sample_cat], axis=1)
    sample_encoded[num_cols] = _scaler.transform(sample_encoded[num_cols])
    return sample_encoded[feature_columns]


model, encoder, scaler, label_encoder, feature_columns, metadata, explainer = load_artifacts()
cat_cols = metadata["cat_cols"]
num_cols = metadata["num_cols"]
cat_options = metadata["category_options"]
num_ranges = metadata["numeric_ranges"]

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎗️ Breast Cancer\nSurvival Prediction")
    st.caption("Prediction Dashboard")
    st.divider()
    st.markdown("**Navigation**")
    page = st.radio(
        "Navigation",
        ["🏠 Home", "🔮 Make Prediction", "📊 Model Performance", "🧠 Feature Analysis", "📄 Documentation"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Powered by Machine Learning")
    st.caption("© 2026 Breast Cancer Prediction System")

st.markdown('<div class="status-banner">✅ Model loaded and ready</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# HOME
# ---------------------------------------------------------------------------
if page == "🏠 Home":
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🎗️ Breast Cancer Survival Prediction</h1>
            <p>AI-Powered Clinical Decision Support Tool</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.4, 1])

    with col1:
        st.markdown(
            """
            <div class="card">
            <h3>ℹ️ About This Tool</h3>
            This dashboard uses a tuned XGBoost model to predict a breast cancer
            patient's likely outcome (Alive / Dead) from clinical and pathological
            features. It's designed as a research and education demo of an
            explainable, clinically-informed prediction workflow — not a diagnostic tool.
            <br><br>
            <b>Features:</b>
            <ul>
                <li>XGBoost model selected from 5 candidate algorithms</li>
                <li>Interactive prediction interface</li>
                <li>Explainable AI (SHAP) for prediction transparency</li>
                <li>Model performance comparison across all 5 algorithms tested</li>
                <li>Global and per-patient feature importance</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="card">
            <h3>📌 Quick Stats</h3>
            <table style="width:100%; font-size:0.95rem;">
                <tr><td>Dataset Size</td><td style="text-align:right;">4,024 patients</td></tr>
                <tr><td>Features</td><td style="text-align:right;">15 clinical parameters</td></tr>
                <tr><td>Best Model</td><td style="text-align:right;">XGBoost</td></tr>
                <tr><td>Accuracy</td><td style="text-align:right;">~89.3%</td></tr>
                <tr><td>ROC-AUC</td><td style="text-align:right;">0.84</td></tr>
            </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="card">
        <h3>🩺 Clinical Features Used</h3>
        <p>{" &nbsp;·&nbsp; ".join(num_cols + cat_cols)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# MAKE PREDICTION
# ---------------------------------------------------------------------------
elif page == "🔮 Make Prediction":
    st.header("🔮 Make a Prediction")
    st.caption("Enter patient details to get a predicted outcome and a SHAP explanation.")

    with st.form("patient_form"):
        col1, col2 = st.columns(2)
        inputs = {}

        with col1:
            st.subheader("Numeric measurements")
            for c in num_cols:
                lo, hi = num_ranges[c]
                default = (lo + hi) / 2
                step = 1.0 if float(hi).is_integer() and float(lo).is_integer() else 0.1
                inputs[c] = st.number_input(c, min_value=float(lo), max_value=float(hi) * 1.5,
                                             value=float(default), step=step)

        with col2:
            st.subheader("Clinical categories")
            for c in cat_cols:
                inputs[c] = st.selectbox(c, options=cat_options[c])

        submitted = st.form_submit_button("Predict", use_container_width=True)

    if submitted:
        row = pd.DataFrame([inputs])
        row_cat = pd.DataFrame(
            encoder.transform(row[cat_cols]),
            columns=encoder.get_feature_names_out(cat_cols),
            index=row.index,
        )
        row_encoded = pd.concat([row[num_cols], row_cat], axis=1)
        row_encoded[num_cols] = scaler.transform(row_encoded[num_cols])
        row_encoded = row_encoded[feature_columns]

        proba_dead = model.predict_proba(row_encoded)[0, 1]
        pred_label = label_encoder.inverse_transform([int(proba_dead >= 0.5)])[0]

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Predicted status", pred_label)
        c2.metric("Predicted risk of Dead", f"{proba_dead:.1%}")

        if pred_label == "Dead":
            st.warning("Model flags this patient profile as higher risk.")
        else:
            st.success("Model flags this patient profile as lower risk.")
        st.caption(
            "Probabilities in the 35–65% range are the least reliable for this model "
            "(see the calibration analysis on the Documentation page)."
        )

        st.subheader("Why the model predicted this (SHAP)")
        shap_values = explainer.shap_values(row_encoded)
        fig = plt.figure()
        shap.plots.waterfall(
            shap.Explanation(
                values=shap_values[0],
                base_values=explainer.expected_value,
                data=row_encoded.iloc[0],
                feature_names=row_encoded.columns.tolist(),
            ),
            show=False,
        )
        st.pyplot(fig, use_container_width=True)
        st.caption("Features pushing the prediction toward 'Dead' are shown in red; toward 'Alive' in blue.")

# ---------------------------------------------------------------------------
# MODEL PERFORMANCE
# ---------------------------------------------------------------------------
elif page == "📊 Model Performance":
    st.header("📊 Model Performance")
    st.caption("Comparison of all 5 algorithms evaluated during model selection (held-out test set, n=805).")

    comparison = pd.DataFrame([
        {"Model": "Logistic Regression", "Accuracy": 0.781, "Precision": 0.387, "Recall": 0.740, "F1": 0.508, "ROC-AUC": 0.852},
        {"Model": "Decision Tree",       "Accuracy": 0.826, "Precision": 0.438, "Recall": 0.488, "F1": 0.462, "ROC-AUC": 0.690},
        {"Model": "Random Forest",       "Accuracy": 0.888, "Precision": 0.709, "Recall": 0.455, "F1": 0.554, "ROC-AUC": 0.840},
        {"Model": "XGBoost",             "Accuracy": 0.893, "Precision": 0.713, "Recall": 0.504, "F1": 0.590, "ROC-AUC": 0.840},
        {"Model": "SVM",                 "Accuracy": 0.836, "Precision": 0.467, "Recall": 0.520, "F1": 0.492, "ROC-AUC": 0.791},
    ]).set_index("Model")

    st.dataframe(
        comparison.style.format("{:.1%}", subset=["Accuracy", "Precision", "Recall", "F1"])
                         .format("{:.3f}", subset=["ROC-AUC"])
                         .highlight_max(axis=0, color="#1e3a2f"),
        use_container_width=True,
    )

    st.bar_chart(comparison[["Accuracy", "Recall", "ROC-AUC"]])

    st.markdown(
        """
        <div class="card">
        <b>Takeaway:</b> XGBoost gives the best overall balance — highest accuracy, precision,
        and F1, essentially tied with Random Forest on specificity and with Logistic Regression
        on ROC-AUC. Logistic Regression catches the most true "Dead" cases (highest recall, 74%)
        but at the cost of many false alarms (lowest precision). XGBoost was selected as the
        deployed model for its balance of reliability and precision.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# FEATURE ANALYSIS
# ---------------------------------------------------------------------------
elif page == "🧠 Feature Analysis":
    st.header("🧠 Feature Analysis (SHAP)")
    st.caption("Global feature importance computed on a sample of the dataset.")

    with st.spinner("Computing SHAP values..."):
        sample_encoded = load_test_sample(encoder, scaler, cat_cols, num_cols, feature_columns)
        shap_values_sample = explainer.shap_values(sample_encoded)

    st.subheader("Global feature importance")
    fig1 = plt.figure()
    shap.summary_plot(shap_values_sample, sample_encoded, plot_type="bar", show=False)
    st.pyplot(fig1, use_container_width=True)

    st.subheader("Feature impact distribution")
    fig2 = plt.figure()
    shap.summary_plot(shap_values_sample, sample_encoded, show=False)
    st.pyplot(fig2, use_container_width=True)

    st.markdown(
        """
        <div class="card">
        <b>Interpretation:</b> Survival Months, Regional Node Positive, Age, Regional Node
        Examined, and Tumor Size are the dominant predictors. Demographic factors (marital
        status, race) and disease-stage categories contribute far less — a reassuring sign
        from a fairness standpoint, since the model leans on disease-progression indicators
        rather than demographics.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# DOCUMENTATION
# ---------------------------------------------------------------------------
elif page == "📄 Documentation":
    st.header("📄 Documentation")

    st.markdown(
        """
        <div class="card">
        <h3>Methodology</h3>
        <ol>
            <li>Cleaned the SEER breast cancer dataset (4,024 patients, 15 clinical features) — removed duplicates, confirmed no missing values.</li>
            <li>80/20 stratified train/test split to preserve the ~85/15 Alive/Dead class balance.</li>
            <li>One-hot encoded 10 categorical features, standard-scaled 5 numeric features.</li>
            <li>Applied SMOTE to the training set only, to balance classes without touching the test distribution.</li>
            <li>Trained and grid-searched 5 models: Logistic Regression, Decision Tree, Random Forest, XGBoost, SVM.</li>
            <li>Selected XGBoost as the deployed model based on best overall F1 / accuracy / precision balance.</li>
            <li>Applied SHAP (TreeExplainer) for both global and per-patient explainability.</li>
        </ol>
        </div>

        <div class="card">
        <h3>Limitations</h3>
        <ul>
            <li>Predicted probabilities in the 35–65% range are less well-calibrated than the extremes — treat mid-range predictions with more caution.</li>
            <li>Recall on the "Dead" class is moderate (~50%); the model misses roughly half of true positive cases in exchange for fewer false alarms.</li>
            <li>Survival Months is itself a strong outcome-adjacent feature — this improves model performance but means predictions partly encode elapsed follow-up time, not just baseline prognosis.</li>
            <li>This is a research/education demo trained on a single retrospective dataset. It is <b>not validated for clinical use</b> and should not inform real patient care decisions.</li>
        </ul>
        </div>

        <div class="card">
        <h3>Data source</h3>
        SEER (Surveillance, Epidemiology, and End Results) breast cancer dataset, 4,024 patient records, 15 clinical and pathological features plus outcome status.
        </div>
        """,
        unsafe_allow_html=True,
    )
