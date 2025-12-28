# train_models.py
import joblib
from sklearn.ensemble import IsolationForest
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector
from tensorflow.keras.callbacks import EarlyStopping

from load_data import load_fault_data
from preprocess_data import extract_features, scale_features, create_sequences

def build_lstm_autoencoder(seq_len: int, n_features: int = 2):
    inputs = Input(shape=(seq_len, n_features))
    x = LSTM(64, activation="tanh", return_sequences=True)(inputs)
    x = LSTM(32, activation="tanh", return_sequences=False)(x)
    x = RepeatVector(seq_len)(x)
    x = LSTM(32, activation="tanh", return_sequences=True)(x)
    x = LSTM(64, activation="tanh", return_sequences=True)(x)
    outputs = LSTM(n_features, activation="linear", return_sequences=True)(x)
    model = Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    return model

def train_and_save_models(csv_path="fault_data.csv", window_size=50, overlap=0.5):
    df = load_fault_data(csv_path)

    # Isolation Forest training
    X, y_win, _ = extract_features(df, window_size, overlap)
    X_scaled, scaler = scale_features(X)
    X_train = X_scaled[y_win == 0]

    iso_forest = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination=0.05,
        random_state=42,
    )
    iso_forest.fit(X_train)

    # LSTM Autoencoder training
    seq_len = window_size
    sequences = create_sequences(df, sequence_length=seq_len)
    auto = build_lstm_autoencoder(seq_len, n_features=2)
    es = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
    auto.fit(
        sequences, sequences,
        epochs=50, batch_size=32,
        shuffle=True, validation_split=0.1,
        callbacks=[es], verbose=1
    )

    # Save models and scaler
    import os
    os.makedirs("models", exist_ok=True)
    joblib.dump(iso_forest, "models/isolation_forest_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    auto.save("models/lstm_autoencoder_model.h5")

if __name__ == "__main__":
    train_and_save_models()
