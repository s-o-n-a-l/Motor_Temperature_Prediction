import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Conv1D, Dense, Dropout, GlobalAveragePooling1D, Input, MaxPooling1D
from pathlib import Path

# --- Config ---
CSV_FILES = [                                         # the monthly CSV files; all are joined
    Path("/home/arvr-lab-16/Downloads/motor temperature /month5 _10device_ids/37bdf528-3a79-458d-87b0-735569882e94.csv"),
] # supports .parquet or .csv
TARGET_COL = "vehicle_dte_km"
GROUP_COL = "device_id"
TIME_COL = "timestamp"
SEQ_LEN = 20
BATCH_SIZE = 256
EPOCHS = 30
MODEL_OUT = "cnn_1d_model.keras"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    df.columns = [c.strip().strip("'\"") for c in df.columns]
    return df


def make_sequences(df: pd.DataFrame, feature_cols: list[str], target_col: str, seq_len: int):
    X_list, y_list = [], []
    groups = df[GROUP_COL].unique() if GROUP_COL in df.columns else [None]

    for g in groups:
        sub = df[df[GROUP_COL] == g] if g is not None else df
        if TIME_COL in sub.columns:
            sub = sub.sort_values(TIME_COL)

        feats = sub[feature_cols].to_numpy(dtype=np.float32)
        target = sub[target_col].to_numpy(dtype=np.float32)

        if len(sub) <= seq_len:
            continue

        for i in range(len(sub) - seq_len):
            X_list.append(feats[i : i + seq_len])
            y_list.append(target[i + seq_len])

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


def build_cnn(input_shape: tuple[int, int]) -> tf.keras.Model:
    model = Sequential([
        Input(shape=input_shape),
        Conv1D(filters=64, kernel_size=3, activation="relu", padding="causal"),
        MaxPooling1D(pool_size=2),
        Conv1D(filters=128, kernel_size=3, activation="relu", padding="causal"),
        GlobalAveragePooling1D(),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model


def main():
    df = load_data(DATA_PATH)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c != TARGET_COL]
    df = df.dropna(subset=feature_cols + [TARGET_COL]).copy()

    # Chronological split before scaling
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    val_df = df.iloc[split_idx:].copy()

    scaler = StandardScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    val_df[feature_cols] = scaler.transform(val_df[feature_cols])

    X_train, y_train = make_sequences(train_df, feature_cols, TARGET_COL, SEQ_LEN)
    X_val, y_val = make_sequences(val_df, feature_cols, TARGET_COL, SEQ_LEN)

    model = build_cnn((SEQ_LEN, len(feature_cols)))
    callbacks = [EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    preds = model.predict(X_val, batch_size=BATCH_SIZE).ravel()
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    mae = mean_absolute_error(y_val, preds)
    r2 = r2_score(y_val, preds)
    print(f"1D CNN Val -> RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")

    model.save(MODEL_OUT)


if __name__ == "__main__":
    main()
