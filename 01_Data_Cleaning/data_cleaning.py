"""
Aim: Load a CSV dataset. Handle missing values, inconsistent formatting, and outliers.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main() -> None:
    data_path = Path(__file__).resolve().parent / "data.csv"
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()

    print("Raw Data (first 5 rows):")
    print(df.head())

    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    df["Age"] = df["Age"].fillna(df["Age"].mean())
    df["Income"] = df["Income"].fillna(df["Income"].mean())
    df["City"] = df["City"].fillna(df["City"].mode()[0])

    df["Name"] = df["Name"].str.strip().str.title()
    df["City"] = df["City"].str.strip().str.title()
    df["Join_Date"] = pd.to_datetime(df["Join_Date"])

    q1 = df["Income"].quantile(0.25)
    q3 = df["Income"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    print(f"\nIncome IQR bounds: {lower_bound:.2f} to {upper_bound:.2f}")

    df_cleaned = df[(df["Income"] >= lower_bound) & (df["Income"] <= upper_bound)]
    print("\nCleaned Data:")
    print(df_cleaned)
    print(f"Rows before: {len(df)} | Rows after: {len(df_cleaned)}")

    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df_cleaned["Income"])
    plt.title("Boxplot of Income After Cleaning")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    df_cleaned["Income"].hist(bins=10)
    plt.title("Histogram of Income After Cleaning")
    plt.xlabel("Income")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
