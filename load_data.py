# load_data.py
import pandas as pd

def load_fault_data(csv_path: str) -> pd.DataFrame:
    """
    Load fault_data.csv and map its columns to:
      timestamp, voltage, current, label.

    Your CSV currently has columns like:
      'Voltage (V)', 'Current (A)', 'timestamp', 'label', etc.
    """

    df = pd.read_csv(csv_path)

    # Map your actual column names to internal names
    col_map = {
        "Voltage (V)": "voltage",
        "Current (A)": "current",
    }
    df = df.rename(columns=col_map)

    # Create timestamp if missing
    if "timestamp" not in df.columns:
        df["timestamp"] = range(len(df))

    # Create label if missing
    if "label" not in df.columns:
        df["label"] = 0

    # Ensure required columns exist
    required = ["voltage", "current"]
    for col in required:
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found even after mapping. "
                f"Available columns: {list(df.columns)}"
            )

    # Keep only what the rest of the pipeline uses
    df = df[["timestamp", "voltage", "current", "label"]].dropna().reset_index(drop=True)
    return df
