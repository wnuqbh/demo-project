from pathlib import Path
import json

from src.data_loader import load_dataset
from src.preprocessing import (
    clean_data,
    handle_missing_values,
    encode_categorical,
    split_features_target,
    split_train_test,
)
from src.model_training import train_random_forest


OUTPUT_PATH = Path("wazuh_ml_predictions.json")


def main():
    df_raw = load_dataset()

    # Keep original fields for logging
    df_log = clean_data(df_raw.copy())
    df_log = handle_missing_values(df_log)

    # Preprocess encoded version for ML
    df_ml = clean_data(df_raw.copy())
    df_ml = handle_missing_values(df_ml)
    df_ml = encode_categorical(df_ml)

    # Split ML data while preserving session_id separately
    X, y, session_ids = split_features_target(df_ml)
    X_train, X_test, y_train, y_test, sid_train, sid_test = split_train_test(X, y, session_ids)

    model = train_random_forest(X_train, y_train)

    # Build matching original test rows for log output
    # Keep session_id in original logs, only remove target
    X_log = df_log.drop(columns=["attack_detected"])
    X_train_log, X_test_log, y_train_log, y_test_log, sid_train_log, sid_test_log = split_train_test(
        X_log,
        df_log["attack_detected"],
        df_log["session_id"]
    )

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = [None] * len(y_pred)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for idx, (_, row) in enumerate(X_test_log.iterrows()):
            event = {
                "event_type": "ml_bruteforce_detection",
                "session_id": str(row["session_id"]),
                "status": "suspicious" if int(y_pred[idx]) == 1 else "normal",
                "prediction": int(y_pred[idx]),
                "login_attempts": int(row["login_attempts"]),
                "failed_logins": int(row["failed_logins"]),
                "ip_reputation_score": float(row["ip_reputation_score"]),
            }
            f.write(json.dumps(event) + "\n")

    print(f"Wrote predictions to {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()