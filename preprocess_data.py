# preprocess_data.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.fft import fft

def window_indices(n_samples: int, window_size: int, overlap: float = 0.5):
    """
    Generate (start, end) indices for sliding windows.
    """
    step = int(window_size * (1 - overlap))
    idx = []
    for start in range(0, n_samples - window_size + 1, step):
        idx.append((start, start + window_size))
    return idx

def extract_features(df: pd.DataFrame, window_size: int = 50, overlap: float = 0.5):
    """
    Extract simple time + frequency domain features per window.

    Inputs:
        df : DataFrame with columns ['timestamp', 'voltage', 'current', 'label']
    Returns:
        X        : feature matrix (n_windows, n_features)
        y_win    : window labels (majority label in window)
        idx_list : list of (start, end) indices for each window
    """
    v = df['voltage'].values
    c = df['current'].values
    labels = df['label'].values

    idx_list = window_indices(len(df), window_size, overlap)
    features = []
    win_labels = []

    for start, end in idx_list:
        v_win = v[start:end]
        c_win = c[start:end]
        lb_win = labels[start:end]

        # Time-domain features
        feats = [
            v_win.mean(), v_win.std(), v_win.max(), v_win.min(),
            c_win.mean(), c_win.std(), c_win.max(), c_win.min()
        ]

        # Frequency-domain features (magnitude of first quarter of FFT)
        fv = np.abs(fft(v_win))[:window_size // 4]
        fc = np.abs(fft(c_win))[:window_size // 4]
        feats.extend([
            fv.mean(), fv.std(), fv.max(),
            fc.mean(), fc.std(), fc.max()
        ])

        features.append(feats)
        # majority label for the window
        win_labels.append(1 if lb_win.sum() > len(lb_win) / 2 else 0)

    X = np.array(features, dtype='float32')
    y_win = np.array(win_labels, dtype='int32')
    return X, y_win, idx_list

def scale_features(X: np.ndarray):
    """
    Fit StandardScaler and transform feature matrix.
    Returns scaled features and the scaler object.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler

def create_sequences(df: pd.DataFrame, sequence_length: int = 50):
    """
    Create sliding sequences of [voltage, current] for LSTM Autoencoder.

    Returns:
        sequences : array of shape (n_sequences, sequence_length, 2)
    """
    data = df[['voltage', 'current']].values.astype('float32')
    seqs = []
    for i in range(len(data) - sequence_length + 1):
        seqs.append(data[i:i+sequence_length])
    return np.array(seqs)
