import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def evaluate(df: pd.DataFrame) -> dict:
    y_true = df['churn'].map({'Yes': 1, 'No': 0})
    y_pred = df['predicted_churn']
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
    }


def main() -> None:
    path = 'reports/predictions.csv'
    df = load_dataset(path)
    metrics = evaluate(df)
    with open('reports/metrics.txt', 'w') as f:
        for key, value in metrics.items():
            f.write(f'{key}: {value:.4f}\n')
    print('Evaluation metrics saved to reports/metrics.txt')


if __name__ == '__main__':
    main()
