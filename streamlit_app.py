# streamlit_app.py
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from tensorflow.keras.models import load_model
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from load_data import load_fault_data
from preprocess_data import extract_features, scale_features, create_sequences
from detect_faults import detect_faults_if, detect_faults_lstm

st.set_page_config(page_title="Power Line Fault Detection", layout="wide")

@st.cache_data
def load_csv(path_or_file):
    return load_fault_data(path_or_file)

@st.cache_resource
def load_models():
    iso_forest = joblib.load("models/isolation_forest_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    autoencoder = load_model("models/lstm_autoencoder_model.h5", compile=False)
    return iso_forest, scaler, autoencoder

def run_detection(df, iso_forest, scaler, autoencoder,
                  window_size=50, overlap=0.5):

    X, y_win, win_idx_list = extract_features(df, window_size, overlap)
    X_scaled = scaler.transform(X)

    # sequences on raw v/i
    sequences = create_sequences(df, sequence_length=window_size)
    y_seq = np.zeros(len(sequences), dtype=int)

    flags_if, scores_if, thr_if = detect_faults_if(iso_forest, X_scaled, y_win)
    flags_lstm, errors_lstm, thr_lstm = detect_faults_lstm(
        autoencoder, sequences, y_seq
    )

    n = min(len(win_idx_list), len(flags_lstm), len(scores_if), len(errors_lstm))
    win_idx_list = win_idx_list[:n]
    flags_if = flags_if[:n]
    flags_lstm = flags_lstm[:n]
    scores_if = scores_if[:n]
    errors_lstm = errors_lstm[:n]

    centers = np.array([(s + e) // 2 for s, e in win_idx_list])
    t = df["timestamp"].values
    v = df["voltage"].values
    c = df["current"].values

    result_df = pd.DataFrame({
        "timestamp": t[centers],
        "center_idx": centers,
        "voltage_center": v[centers],
        "current_center": c[centers],
        "if_score": scores_if,
        "lstm_error": errors_lstm,
        "fault_if": flags_if,
        "fault_lstm": flags_lstm,
    })
    return result_df, win_idx_list, thr_if, thr_lstm

def detect_custom_point(autoencoder, voltage, current, sequence_length):
    point = np.array([[voltage, current]], dtype="float32")  # (1, 2)
    sequence = np.repeat(point[np.newaxis, :, :], sequence_length, axis=1)  # (1, seq_len, 2)
    recon = autoencoder.predict(sequence, verbose=0)
    error = float(np.mean(np.abs(recon - sequence)))
    return error

# ---------------- UI ---------------- #

st.title("⚡ AI-based Fault Detection in Power Lines")

st.markdown(
    "This dashboard uses Isolation Forest and LSTM Autoencoder to detect anomalies "
    "in voltage and current time series."
)

# Sidebar configuration
st.sidebar.header("Configuration")

uploaded = st.sidebar.file_uploader("Upload CSV (fault_data.csv style)", type=["csv"])
use_demo = st.sidebar.checkbox("Use fault_data.csv from project folder", value=True)

window_size = st.sidebar.slider("Window size (samples)", 20, 200, 50, step=10)
overlap = st.sidebar.slider("Window overlap", 0.1, 0.9, 0.5, step=0.1)

if_scale = st.sidebar.slider("IF threshold scale", 0.5, 2.0, 1.0, step=0.1)
lstm_scale = st.sidebar.slider("LSTM threshold scale", 0.5, 2.0, 1.0, step=0.1)

if uploaded is None and not use_demo:
    st.warning("Upload a CSV or enable demo file from sidebar.")
    st.stop()

if uploaded is not None:
    df = load_csv(uploaded)
else:
    df = load_csv("fault_data.csv")

iso_forest, scaler, autoencoder = load_models()

with st.spinner("Running detection..."):
    result_df, win_idx_list, thr_if_base, thr_lstm_base = run_detection(
        df, iso_forest, scaler, autoencoder, window_size, overlap
    )

thr_if = thr_if_base * if_scale
thr_lstm = thr_lstm_base * lstm_scale

result_df["fault_if_adj"] = (result_df["if_score"] > thr_if).astype(int)
result_df["fault_lstm_adj"] = (result_df["lstm_error"] > thr_lstm).astype(int)
result_df["fault_fused"] = (
    (result_df["fault_if_adj"] + result_df["fault_lstm_adj"]) > 0
).astype(int)

n_faults = int(result_df["fault_fused"].sum())
n_total = len(result_df)

# KPIs
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total windows", n_total)
col2.metric("Fault windows (fused)", n_faults)
col3.metric("IF threshold", f"{thr_if:.4f}")
col4.metric("LSTM threshold", f"{thr_lstm:.4f}")

# Tabs: signals, scores, manual input, table
tab1, tab2, tab3, tab4 = st.tabs(["Signals", "Anomaly scores", "Manual input", "Data table"])

t = df["timestamp"].values
v = df["voltage"].values
c = df["current"].values
centers = result_df["center_idx"].values

with tab1:
    st.subheader("Voltage and Current with fault regions")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=("Voltage", "Current"))

    fig.add_trace(
        go.Scatter(x=t, y=v, name="Voltage", mode="lines"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=t, y=c, name="Current", mode="lines"),
        row=2, col=1,
    )

    # red bands for fused faults
    for (start, end), flag in zip(win_idx_list, result_df["fault_fused"].values):
        if flag == 1:
            fig.add_vrect(
                x0=t[start], x1=t[end - 1],
                fillcolor="red", opacity=0.2, line_width=0,
                row=1, col=1
            )
            fig.add_vrect(
                x0=t[start], x1=t[end - 1],
                fillcolor="red", opacity=0.2, line_width=0,
                row=2, col=1
            )

    fig.update_xaxes(title_text="Time index", row=2, col=1)
    fig.update_yaxes(title_text="Voltage", row=1, col=1)
    fig.update_yaxes(title_text="Current", row=2, col=1)
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Isolation Forest score and LSTM reconstruction error")
    fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                         subplot_titles=("IF score", "LSTM error"))

    fig2.add_trace(
        go.Scatter(x=result_df["timestamp"], y=result_df["if_score"], name="IF score"),
        row=1, col=1,
    )
    fig2.add_hline(y=thr_if, line_dash="dash", line_color="red", row=1, col=1)

    fig2.add_trace(
        go.Scatter(x=result_df["timestamp"], y=result_df["lstm_error"], name="LSTM error"),
        row=2, col=1,
    )
    fig2.add_hline(y=thr_lstm, line_dash="dash", line_color="green", row=2, col=1)

    fig2.update_xaxes(title_text="Time", row=2, col=1)
    fig2.update_yaxes(title_text="IF score", row=1, col=1)
    fig2.update_yaxes(title_text="Error", row=2, col=1)
    fig2.update_layout(height=600)
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.subheader("Manual fault check (LSTM)")
    col_left, col_right = st.columns(2)

    with col_left:
        voltage_input = st.number_input("Voltage (V)", value=float(v.mean()), step=10.0)
        current_input = st.number_input("Current (A)", value=float(c.mean()), step=5.0)
        if st.button("Check fault"):
            error = detect_custom_point(autoencoder, voltage_input, current_input, window_size)
            is_fault = error > thr_lstm
            status = "FAULT" if is_fault else "Normal"
            st.write(f"Reconstruction error: **{error:.4f}**")
            st.write(f"Threshold: **{thr_lstm:.4f}**")
            st.write(f"Status: **{status}**")

    with col_right:
        st.write("Hint: Try extreme values (very low V and high I) to see anomaly behavior.")

with tab4:
    st.subheader("Window-level anomaly table")
    st.dataframe(result_df.head(500))
    csv = result_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download full results", csv, "fault_detection_results.csv", "text/csv")

st.success("Dashboard ready. Adjust thresholds from the sidebar and explore anomalies.")
