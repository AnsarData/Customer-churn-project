# Customer Churn ML Project

A Telco customer churn prediction pipeline built with Python, pandas, scikit-learn, and Streamlit.

This repository demonstrates a complete machine learning workflow from raw data ingestion through model deployment.

## What this project does

- Loads a customer churn dataset from `data/raw/telco_churn.csv`
- Cleans and standardizes the raw data
- Builds additional features, including `tenure_ratio`
- Trains a classification model to predict whether a customer will churn
- Saves the trained model artifact to `models/churn_model.pkl`
- Provides a Streamlit app for uploading new CSV files and generating churn predictions

## Key concepts

- **Data cleaning**: normalize column names, remove duplicates, and prepare the data for modeling
- **Feature engineering**: compute new variables and convert categorical values into model-ready columns
- **Model training**: use a Random Forest classifier to learn from historical churn behavior
- **Prediction**: preprocess input the same way as training data to produce valid churn predictions
- **Deployment**: use Streamlit to create a lightweight web interface for the model

## Project structure

- `data/raw/` - raw dataset files
- `data/processed/` - cleaned and feature-engineered datasets
- `notebooks/` - exploratory notebooks and analysis artifacts
- `src/data/` - raw data loading and cleaning script
- `src/features/` - feature engineering script
- `src/models/` - train and prediction code
- `src/visualization/` - optional plotting and visualization helpers
- `app/` - Streamlit application for inference
- `models/` - saved model files
- `reports/` - output reports and prediction exports

## Files and responsibilities

- `src/data/make_dataset.py`
  - Reads raw CSV from `data/raw`
  - Normalizes column names
  - Removes duplicates and missing customer IDs
  - Writes cleaned data to `data/processed/cleaned.csv`

- `src/features/build_features.py`
  - Loads cleaned data
  - Converts numeric columns like `totalcharges`
  - Adds derived features such as `tenure_ratio`
  - Writes feature data to `data/processed/features.csv`

- `src/models/train_model.py`
  - Loads feature data
  - Encodes categorical variables
  - Trains a Random Forest model
  - Writes the model artifact to `models/churn_model.pkl`

- `app/streamlit_app.py`
  - Serves a web app for uploading CSV data
  - Prepares uploaded data using the same preprocessing logic
  - Returns churn predictions for each customer record

## Setup

1. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the data pipeline

1. Clean raw data:

```bash
python src/data/make_dataset.py
```

2. Build features:

```bash
python src/features/build_features.py
```

3. Train the model:

```bash
python src/models/train_model.py
```

## Run the Streamlit app

```bash
python -m streamlit run app/streamlit_app.py
```

Then open the local URL shown in the terminal and upload a CSV file to see churn predictions.

## Notes for GitHub

- `data/raw/telco_churn.csv` is the original dataset source
- `data/processed/cleaned.csv` is the cleaned version used for modeling
- `models/churn_model.pkl` is the serialized trained model
- Avoid pushing very large raw data files unless necessary

## Example GitHub description

"A Telco churn prediction project featuring data cleaning, feature engineering, Random Forest training, and a Streamlit deployment interface."
