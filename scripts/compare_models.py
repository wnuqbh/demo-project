from src.data_loader import load_dataset
from src.preprocessing import (
    clean_data,
    handle_missing_values,
    encode_categorical,
    split_features_target,
    split_train_test
)
from src.model_training import train_random_forest
from src.evaluation import evaluate_predictions
from src.threshold import threshold_predict


def main():
    df = load_dataset()

    # ===== PREPROCESS FOR ML =====
    df_ml = clean_data(df.copy())
    df_ml = handle_missing_values(df_ml)
    df_ml = encode_categorical(df_ml)

    X, y = split_features_target(df_ml)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    # ===== RANDOM FOREST =====
    rf_model = train_random_forest(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)

    rf_results = evaluate_predictions(y_test, y_pred_rf)

    print("=== Random Forest ===")
    print(rf_results)

    # ===== THRESHOLD =====
    df_threshold = clean_data(df.copy())
    df_threshold = handle_missing_values(df_threshold)

    X_thr = df_threshold.drop(columns=["attack_detected"])
    y_thr = df_threshold["attack_detected"]

    X_train_thr, X_test_thr, y_train_thr, y_test_thr = split_train_test(X_thr, y_thr)

    y_pred_thr = threshold_predict(X_test_thr)

    threshold_results = evaluate_predictions(y_test_thr, y_pred_thr)

    print("\n=== Threshold-Based Detection ===")
    print(threshold_results)


if __name__ == "__main__":
    main()