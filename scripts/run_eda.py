from src.data_loader import load_dataset
from src.preprocessing import (
    clean_data,
    handle_missing_values,
    encode_categorical,
    split_features_target,
    split_train_test
)


def main():
    df = load_dataset()

    df_clean = clean_data(df)
    df_clean = handle_missing_values(df_clean)

    df_encoded = encode_categorical(df_clean)

    X, y = split_features_target(df_encoded)

    X_train, X_test, y_train, y_test = split_train_test(X, y)

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)
    print("\nEncoded columns:")
    print(X.columns.tolist())


if __name__ == "__main__":
    main()