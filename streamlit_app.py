import numpy as np
import pandas as pd
import streamlit as st

from src.modeling.predict import StreamingPredictor, run_stream

st.set_page_config(
    page_title="Machinery Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
}
.hero {
    padding: 30px;
    border-radius: 20px;
    background: linear-gradient(120deg,#102a43,#164e63);
    border: 1px solid #22d3ee;
}
.hero h1 {
    color: #67e8f9;
}
</style>
<div class="hero">
    <h1>⚙️ Machinery Predictive Maintenance AI</h1>
    <p>GRU-powered engine failure prediction using NASA C-MAPSS FD001</p>
    <p>Intelligent monitoring • Early warning • Maintenance planning</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return StreamingPredictor()

def generate_demo(predictor, cycles):
    """
    Synthetic data for demonstrating inference only.
    Not NASA data and not representative validation data.
    """
    rng = np.random.default_rng(42)
    data = {}

    for i, col in enumerate(predictor.feature_cols):
        mean = float(predictor.imputer.statistics_[i])
        scale = float(predictor.scaler.scale_[i])

        if not np.isfinite(mean):
            mean = 0.0

        if not np.isfinite(scale) or scale == 0:
            scale = 1.0

        data[col] = rng.normal(mean, scale, cycles)

    df = pd.DataFrame(data)
    df.insert(0, "time_cycles", range(1, cycles + 1))
    df.insert(0, "unit_number", 1)

    return df

st.sidebar.title("⚙️ Control Panel")

st.sidebar.info("""
Model: GRU  
Framework: PyTorch  
Dataset: NASA FD001  
Prediction horizon: 24 cycles  
History required: 30 cycles
""")

mode = st.sidebar.radio(
    "Select input mode",
    ["Synthetic Demo", "Upload Sensor CSV"]
)

try:
    predictor = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

cols = st.columns(4)

cols[0].metric("Input Features", len(predictor.feature_cols))
cols[1].metric("Sequence Length", predictor.sequence_length)
cols[2].metric("Prediction Horizon", "24 cycles")
cols[3].metric("Alert Threshold", f"{predictor.threshold:.0%}")

st.warning(
    "Research prototype using simulated turbofan data. "
    "Operational cycles are not hours. "
    "Not intended for real-world maintenance decisions."
)

if mode == "Synthetic Demo":

    cycles = st.sidebar.slider(
        "Number of sensor cycles",
        min_value=30,
        max_value=200,
        value=100
    )

    st.info(
        "Synthetic sensor readings generated around training "
        "feature statistics. Predictions demonstrate the actual "
        "model, but do not represent real engine condition."
    )

    data = generate_demo(predictor, cycles)

else:

    uploaded = st.sidebar.file_uploader(
        "Upload sensor history CSV",
        type=["csv"]
    )

    required = (
        ["unit_number", "time_cycles"]
        + predictor.feature_cols
    )

    st.write("Required CSV columns:")
    st.code(", ".join(required))

    if uploaded is None:
        st.stop()

    try:
        data = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Unable to read CSV: {e}")
        st.stop()

required = ["unit_number", "time_cycles"] + predictor.feature_cols
missing = [c for c in required if c not in data.columns]

if missing:
    st.error(f"Missing required columns: {', '.join(missing)}")
    st.stop()

if data.empty:
    st.error("The CSV is empty.")
    st.stop()

try:
    data = data[required].copy()

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="raise")

    if not np.isfinite(
        data[["unit_number", "time_cycles"]].to_numpy()
    ).all():
        raise ValueError("Engine IDs and cycles must be finite.")

    if not np.equal(
        data[["unit_number", "time_cycles"]].to_numpy(),
        np.floor(data[["unit_number", "time_cycles"]].to_numpy())
    ).all():
        raise ValueError("Engine IDs and cycles must be integers.")

    if (data[["unit_number", "time_cycles"]] < 1).any().any():
        raise ValueError("Engine IDs and cycles must be positive.")

    if np.isinf(
        data[predictor.feature_cols].to_numpy()
    ).any():
        raise ValueError("Sensor inputs cannot contain infinity.")

    data["unit_number"] = data["unit_number"].astype(int)
    data["time_cycles"] = data["time_cycles"].astype(int)

    data = data.sort_values(
        ["unit_number", "time_cycles"]
    ).reset_index(drop=True)

    for engine, group in data.groupby("unit_number"):
        if len(group) > 1 and not group["time_cycles"].diff().iloc[1:].eq(1).all():
            raise ValueError(
                f"Engine {engine} must have consecutive, "
                "non-duplicate cycles."
            )

except Exception as e:
    st.error(f"Invalid input data: {e}")
    st.stop()

st.subheader("📡 Sensor Data Overview")

c1, c2, c3 = st.columns(3)
c1.metric("Sensor Records", len(data))
c2.metric("Engines", data["unit_number"].nunique())
c3.metric("Sensor Channels", 21)

with st.expander("View incoming sensor data"):
    st.dataframe(data, use_container_width=True)

# The existing predictor keeps mutable engine buffers.
# Create a fresh instance per inference run to avoid cross-session
# or repeated-run history contamination.
if st.button(
    "🚀 Run AI Failure Prediction",
    type="primary",
    use_container_width=True
):

    try:
        with st.spinner("Analyzing engine sensor sequences..."):

            fresh_predictor = StreamingPredictor()

            results = run_stream(
                data,
                fresh_predictor,
                delay=0
            )

    except Exception as e:
        st.error(f"Inference failed: {e}")
        st.stop()

    if results.empty:
        st.warning(
            "Not enough consecutive history. "
            f"At least {predictor.sequence_length} cycles "
            "are required per engine."
        )
        st.stop()

    st.session_state["prediction_results"] = results

if "prediction_results" in st.session_state:

    results = st.session_state["prediction_results"]

    st.divider()
    st.subheader("🧠 AI Prediction Results")

    total = len(results)
    alerts = int((results["status"] == "ALERT").sum())
    normal = int((results["status"] == "NORMAL").sum())
    maximum = results["failure_probability"].max()

    a, b, c, d = st.columns(4)

    a.metric("Predictions", total)
    b.metric("Alert Records", alerts)
    c.metric("Normal Records", normal)
    d.metric("Maximum Model Probability", f"{maximum:.2%}")

    if alerts > 0:
        st.error(
            "⚠️ ALERT: The model crossed its failure-risk "
            "threshold in one or more prediction windows."
        )
    else:
        st.success(
            "✓ No prediction window crossed the model's "
            "alert threshold."
        )

    st.caption(
        "Alert counts represent scored cycles, not unique "
        "machine failures. Model probability is not a "
        "guaranteed or calibrated failure probability."
    )

    engines = sorted(results["unit_number"].unique())

    selected_engine = st.selectbox(
        "Select engine for visualization",
        engines
    )

    engine_results = results[
        results["unit_number"] == selected_engine
    ].copy()

    st.subheader("📈 Failure Probability Over Time")

    chart = engine_results.set_index("time_cycles")[
        ["failure_probability"]
    ]

    chart["alert_threshold"] = predictor.threshold

    st.line_chart(
        chart,
        y_label="Model probability (0–1)",
        x_label="Operational cycle",
        use_container_width=True
    )

    st.subheader("📊 Alert Distribution")

    distribution = pd.DataFrame({
        "Records": [normal, alerts]
    }, index=["NORMAL", "ALERT"])

    st.bar_chart(distribution)

    st.subheader("📋 Detailed Predictions")

    display = results.copy()
    display["failure_probability"] = (
        display["failure_probability"] * 100
    ).round(2)

    display = display.rename(columns={
        "unit_number": "Engine ID",
        "time_cycles": "Operational Cycle",
        "failure_probability": "Failure Probability (%)",
        "status": "Status"
    })

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Prediction Report (CSV)",
        results.to_csv(index=False).encode("utf-8"),
        file_name="machinery_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.divider()
    st.subheader("🔬 Model Validation Results")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Precision", "82.76%")
    m2.metric("Recall", "96.00%")
    m3.metric("F1 Score", "88.89%")
    m4.metric("Accuracy", "96.76%")

    st.caption(
        "Previously reported engine-disjoint validation results. "
        "These are not calculated from the uploaded data. "
        "The reserved test split was not used."
    )

st.divider()

st.markdown("""
### About the project

This dashboard integrates a trained Gated Recurrent Unit
(GRU) neural network with an interactive predictive
maintenance interface.

**Technology:** Python · PyTorch · GRU · Scikit-learn ·
Pandas · NumPy · Streamlit

**Dataset:** NASA C-MAPSS FD001 simulated turbofan engines

**Project:** Axlero Data Science & ML Internship

**Status:** Research prototype — not a production
maintenance or aircraft safety system.
""")
