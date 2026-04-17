import joblib
import pandas as pd


def load_model(path: str):
    return joblib.load(path)


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def prepare_prediction_data(df: pd.DataFrame, model):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

    if 'totalcharges' in df.columns:
        df['totalcharges'] = pd.to_numeric(df['totalcharges'], errors='coerce')

    if 'tenure' in df.columns and 'tenure_ratio' not in df.columns:
        df['tenure_ratio'] = pd.to_numeric(df['tenure'], errors='coerce') / pd.to_numeric(df['tenure'], errors='coerce').max()

    df = df.drop(columns=[col for col in ['churn', 'customerid'] if col in df.columns])

    if hasattr(model, 'feature_names_in_'):
        expected = list(model.feature_names_in_)
        df = pd.get_dummies(df)
        missing = [col for col in expected if col not in df.columns]
        if missing:
            for col in missing:
                df[col] = 0
        df = df.reindex(columns=expected, fill_value=0)
        return df

    features = df.select_dtypes(include=['number'])
    if features.empty:
        features = df.apply(pd.to_numeric, errors='coerce')
    return features


def predict(model, df: pd.DataFrame) -> pd.DataFrame:
    features = prepare_prediction_data(df, model)
    preds = model.predict(features)
    df['predicted_churn'] = preds
    return df


def main() -> None:
    model_path = 'models/churn_model.pkl'
    input_path = 'data/processed/features.csv'
    output_path = 'reports/predictions.csv'

    model = load_model(model_path)
    df = load_data(input_path)
    results = predict(model, df)
    results.to_csv(output_path, index=False)
    print(f'Predictions saved to {output_path}')


if __name__ == '__main__':
    main()
