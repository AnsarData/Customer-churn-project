import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def plot_churn_distribution(df: pd.DataFrame, output_path: str) -> None:
    plt.figure(figsize=(8, 5))
    sns.countplot(x='churn', data=df)
    plt.title('Churn Distribution')
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    data_path = 'data/processed/cleaned.csv'
    output_path = 'reports/figures/churn_distribution.png'

    df = load_data(data_path)
    plot_churn_distribution(df, output_path)
    print(f'Figure saved to {output_path}')


if __name__ == '__main__':
    main()
