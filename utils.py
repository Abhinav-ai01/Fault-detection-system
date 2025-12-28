# utils.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_results(df: pd.DataFrame,
                 win_idx_list,
                 flags,
                 scores_if,
                 errors_lstm,
                 thr_if,
                 thr_lstm):
    """
    Offline visualization of:
      - voltage/current over time with fault windows marked
      - Isolation Forest scores and LSTM reconstruction errors.

    Args:
        df           : DataFrame with ['timestamp','voltage','current','label']
        win_idx_list : list of (start, end) indices for windows
        flags        : 0/1 array (fault flag per window/sequence)
        scores_if    : IF anomaly scores per window (same length as flags)
        errors_lstm  : LSTM reconstruction error per sequence
        thr_if       : IF threshold
        thr_lstm     : LSTM threshold
    """
    t = df["timestamp"].values
    v = df["voltage"].values
    c = df["current"].values

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    # Voltage
    axes[0].plot(t, v, label="Voltage")
    axes[0].set_ylabel("Voltage")
    axes[0].legend()

    # Current
    axes[1].plot(t, c, label="Current", color="orange")
    axes[1].set_ylabel("Current")
    axes[1].legend()

    # Map window-level scores to center indices
    centers = [(s + e) // 2 for s, e in win_idx_list[:len(flags)]]

    axes[2].plot(centers, scores_if[:len(flags)], label="IF score")
    axes[2].plot(centers, errors_lstm, label="LSTM error")
    axes[2].axhline(thr_if, color="r", linestyle="--", label="IF threshold")
    axes[2].axhline(thr_lstm, color="g", linestyle="--", label="LSTM threshold")
    axes[2].set_ylabel("Anomaly scores")
    axes[2].set_xlabel("Time index")
    axes[2].legend()

    # Shade detected fault windows on voltage/current plots
    for (start, end), flag in zip(win_idx_list, flags):
        if flag == 1:
            axes[0].axvspan(t[start], t[end - 1], color="red", alpha=0.2)
            axes[1].axvspan(t[start], t[end - 1], color="red", alpha=0.2)

    plt.tight_layout()
    plt.show()
