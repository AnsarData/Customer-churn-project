import joblib
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# ----------------------------
# Load dataset
# ----------------------------
def load_features(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


# ----------------------------
# Ensure dataset exists
# ----------------------------
def ensure_features_exist() -> str:
    feature_path = Path("data/processed/features.csv")

    if not feature_path.exists():
        print("Feature file missing. Please run feature engineering first.")
        raise FileNotFoundError("features.csv not found")

    return str(feature_path)


# ----------------------------
# Train model
# ----------------------------
def train_model(df: pd.DataFrame):

    # Fix column names (standardization)
    df.columns = df.columns.str.lower()

    # Target variable
    target = df["churn"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})

    # Drop rows where churn is not mapped correctly
    df = df.loc[target.notna()].copy()
    target = target.loc[df.index]

    # Drop target + non-useful columns
    X = df.drop(columns=["churn", "customerid"], errors="ignore")

    # Keep only numeric + encoded columns
    X = pd.get_dummies(X)

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, target, test_size=0.2, random_state=42
    )

    # Model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Prediction
    predictions = model.predict(X_test)

    # Evaluation
    print("\nAccuracy:", accuracy_score(y_test, predictions))
    print("\nClassification Report:\n", classification_report(y_test, predictions))

    return model, X.columns


# ----------------------------
# Save model
# ----------------------------
def save_model(model, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


# ----------------------------
# MAIN
# ----------------------------
def main() -> None:
    data_path = ensure_features_exist()
    model_path = "models/churn_model.pkl"

    df = load_features(data_path)

    model, feature_columns = train_model(df)

    save_model(model, model_path)

    print(f"\nModel saved to {model_path}")


if __name__ == "__main__":
    main()