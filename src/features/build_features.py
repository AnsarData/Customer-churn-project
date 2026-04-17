from pathlib import Path

import pandas as pd


def load_processed_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # numeric conversion for the total charges field
    if "totalcharges" in df.columns:
        df["totalcharges"] = pd.to_numeric(df["totalcharges"], errors="coerce")

    # include a ratio-based tenure feature for the model
    if "tenure" in df.columns:
        df["tenure_ratio"] = df["tenure"] / df["tenure"].max()
    else:
        df["tenure_ratio"] = 0.0

    # preserve the rest of the cleaned dataset so feature encoding is consistent
    return df


def save_features(df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> None:
    input_path = "data/processed/cleaned.csv"
    output_path = "data/processed/features.csv"

    df = load_processed_data(input_path)
    features = engineer_features(df)
    save_features(features, output_path)

    print("Feature dataset saved correctly")


if __name__ == "__main__":
    main()