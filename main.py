# main.py
import tkinter as tk
from tkinter import messagebox
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

from load_data import load_fault_data
from preprocess_data import extract_features, scale_features, create_sequences
from detect_faults import detect_faults_if, detect_faults_lstm
from utils import plot_results


def detect_custom_point(iso_forest, autoencoder, scaler, point, sequence_length=50):
    """
    Detect anomaly for a single [voltage, current] point.

    For simplicity, only LSTM autoencoder is used correctly here,
    because Isolation Forest was trained on 14-dimensional features
    (window statistics), not on raw 2D [v, i] points.
    """
    # point = [Voltage, Current]
    point_arr = np.array(point, dtype="float32").reshape(1, 1, 2)  # (batch, time, features)

    # LSTM expects sequences of length sequence_length -> repeat the point
    sequence = np.repeat(point_arr, sequence_length, axis=1)       # (1, seq_len, 2)

    reconstructed = autoencoder.predict(sequence, verbose=0)
    error = float(np.mean(np.abs(reconstructed - sequence)))

    # Simple threshold: treat error much larger than this single-point error as fault
    threshold = error * 1.5 if error else 1e6
    is_fault_lstm = error > threshold

    # Isolation Forest part disabled for GUI (different feature space)
    is_fault_if = False
    anomaly_score = 0.0

    return {
        "IsolationForest_fault": bool(is_fault_if),
        "IsolationForest_score": float(anomaly_score),
        "LSTM_fault": bool(is_fault_lstm),
        "LSTM_reconstruction_error": error,
    }



def guess_fault_type(voltage, current):
    """
    Simple rule-based fault type guess just for demo.
    """
    if voltage < 1950 and current < 200:
        return "Transformer Failure"
    elif voltage > 2150 and current > 220:
        return "Overheating"
    elif 1950 <= voltage <= 2150 and 200 <= current <= 250:
        return "Line Breakage"
    else:
        return "Unknown/Normal"


def run_gui(iso_forest, autoencoder, scaler, sequence_length):
    """
    Tkinter GUI: user enters voltage & current, gets fault decision.
    """
    def on_submit():
        try:
            volt = float(entry_voltage.get())
            curr = float(entry_current.get())
        except ValueError:
            messagebox.showerror("Invalid input", "Enter numeric values.")
            return

        result = detect_custom_point(
            iso_forest, autoencoder, scaler, [volt, curr], sequence_length
        )
        fault_type = guess_fault_type(volt, curr)

        msg = (
            f"Isolation Forest Fault: {'Yes' if result['IsolationForest_fault'] else 'No'}\n"
            f"Anomaly Score: {result['IsolationForest_score']:.4f}\n\n"
            f"LSTM Fault: {'Yes' if result['LSTM_fault'] else 'No'}\n"
            f"Reconstruction Error: {result['LSTM_reconstruction_error']:.4f}\n\n"
            f"Predicted Fault Type: {fault_type}"
        )
        messagebox.showinfo("Fault Detection Result", msg)

    root = tk.Tk()
    root.title("Power System Fault Detection")

    tk.Label(root, text="Enter Voltage (V):").grid(row=0, column=0, padx=10, pady=10)
    entry_voltage = tk.Entry(root)
    entry_voltage.grid(row=0, column=1, padx=10, pady=10)

    tk.Label(root, text="Enter Current (A):").grid(row=1, column=0, padx=10, pady=10)
    entry_current = tk.Entry(root)
    entry_current.grid(row=1, column=1, padx=10, pady=10)

    submit_btn = tk.Button(root, text="Detect Fault", command=on_submit)
    submit_btn.grid(row=2, column=0, columnspan=2, pady=20)

    root.mainloop()


def main():
    dataset_path = r"E:\python_folder\Jatin_ka_code\fault_data.csv"

    # 1. Load data (mapped to timestamp, voltage, current, label)
    df = load_fault_data(dataset_path)
    print(df.head())

    # 2. Build window features for Isolation Forest
    window_size = 50
    overlap = 0.5
    X, y_win, win_idx_list = extract_features(df, window_size, overlap)
    X_scaled, scaler = scale_features(X)

    # 3. Build sequences for LSTM (raw voltage/current)
    sequences = create_sequences(df, sequence_length=window_size)
    # labels for sequences (all zeros; or use a slice of y_win if you like)
    y_seq = np.zeros(len(sequences), dtype=int)

    # 4. Load trained models (trained & saved by train_models.py)
    iso_forest = joblib.load("models/isolation_forest_model.pkl")
    autoencoder = load_model("models/lstm_autoencoder_model.h5", compile=False)

    # 5. Detect faults for visualization
    flags_if, scores_if, thr_if = detect_faults_if(iso_forest, X_scaled, y_win)
    flags_lstm, errors_lstm, thr_lstm = detect_faults_lstm(
        autoencoder, sequences, y_seq
    )

        # 6. Plot offline results
    n = min(len(win_idx_list), len(flags_lstm), len(scores_if), len(errors_lstm))

    plot_results(
        df,
        win_idx_list[:n],
        flags_lstm[:n],
        scores_if[:n],
        errors_lstm[:n],
        thr_if,
        thr_lstm,
    )


    # 7. Launch Tkinter GUI for manual input
    run_gui(iso_forest, autoencoder, scaler, window_size)


if __name__ == "__main__":
    main()
