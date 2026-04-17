import pandas as pd


def load_raw_data(path: str) -> pd.DataFrame:
    """Load raw churn data from CSV."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and preprocess raw churn data."""
    df = df.copy()
    df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]
    df = df.drop_duplicates()
    df = df.dropna(subset=['customerid'])
    return df


from pathlib import Path

def save_processed_data(df: pd.DataFrame, path: str) -> None:
    """Save cleaned data to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> None:
    raw_path = 'data/raw/telco_churn.csv'
    processed_path = 'data/processed/cleaned.csv'

    df = load_raw_data(raw_path)
    cleaned = clean_data(df)
    save_processed_data(cleaned, processed_path)
    print(f'Processed data saved to {processed_path}')


if __name__ == '__main__':
    main()
