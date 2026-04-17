import pandas as pd


def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def save_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)


def summarize_dataframe(df: pd.DataFrame) -> str:
    return df.describe(include='all').to_string()
