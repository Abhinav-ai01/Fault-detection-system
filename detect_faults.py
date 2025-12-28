# detect_faults.py
import numpy as np
from sklearn.metrics import classification_report

def detect_faults_if(iso_forest, X_scaled, y_true=None):
    """
    Run Isolation Forest and compute binary fault flags + anomaly scores.

    Args:
        iso_forest : trained IsolationForest model
        X_scaled   : scaled feature matrix (n_windows, n_features)
        y_true     : optional true labels for evaluation (0/1)

    Returns:
        flags   : 0/1 fault flag per window
        scores  : anomaly score per window (higher = more anomalous)
        thresh  : score threshold used to flag faults
    """
    scores = -iso_forest.score_samples(X_scaled)  # higher = more anomalous
    thresh = np.percentile(scores, 95)
    flags = (scores > thresh).astype(int)

    if y_true is not None:
        print("Isolation Forest report:")
        print(classification_report(y_true, flags))

    return flags, scores, thresh

def detect_faults_lstm(autoencoder, sequences, y_seq=None):
    """
    LSTM autoencoder anomaly detection using reconstruction error.
    """
    recon = autoencoder.predict(sequences, verbose=0)
    errors = np.mean((sequences - recon) ** 2, axis=(1, 2))
    thresh = np.percentile(errors, 95)
    flags = (errors > thresh).astype(int)

    if y_seq is not None:
        print("LSTM Autoencoder report:")
        print(classification_report(y_seq, flags))

    return flags, errors, thresh
