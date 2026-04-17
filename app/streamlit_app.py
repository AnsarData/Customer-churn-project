import sys
from pathlib import Path

# Ensure the project root is available for imports when running from the app folder.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.models.predict_model import load_model, predict

MODEL_PATH = Path("models/churn_model.pkl")
SAMPLE_PATH = Path("data/raw/telco_churn.csv")


def load_uploaded_data(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)


@st.cache_data
def load_churn_model(path: Path):
    try:
        return load_model(str(path))
    except FileNotFoundError:
        return None


def format_predictions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "predicted_churn" in df.columns:
        df["predicted_churn"] = df["predicted_churn"].map({1: "Yes", 0: "No"})
    return df


def main() -> None:
    st.set_page_config(page_title="Telco Churn Predictor", layout="wide")
    st.title("Telco Customer Churn Prediction")
    st.write(
        "Upload a customer churn CSV file and generate predictions using the trained Random Forest model."
    )

    model = load_churn_model(MODEL_PATH)
    if model is None:
        st.error(
            f"Model file not found at `{MODEL_PATH}`. Run `python src/models/train_model.py` first to train the model."
        )
        return

    uploaded_file = st.file_uploader("Upload customer data CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            df = load_uploaded_data(uploaded_file)
        except Exception as exc:
            st.error(f"Unable to read the uploaded file: {exc}")
            return

        st.subheader("Input preview")
        st.dataframe(df.head())

        results = predict(model, df)
        results = format_predictions(results)

        st.subheader("Predictions")
        st.dataframe(results.head())

        csv = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download predictions",
            data=csv,
            file_name="predictions.csv",
            mime="text/csv",
        )
    else:
        st.info("Upload a CSV file with customer records to generate churn predictions.")
        if SAMPLE_PATH.exists():
            st.write("### Sample input data")
            sample_df = pd.read_csv(SAMPLE_PATH)
            st.dataframe(sample_df.head())


if __name__ == "__main__":
    main()
