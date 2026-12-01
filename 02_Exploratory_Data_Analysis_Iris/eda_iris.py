"""
Aim: Load a dataset, calculate descriptive summary statistics, create univariate and
bivariate visualizations using Matplotlib and Seaborn, and identify features and target variables.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris


def main() -> None:
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "target"]
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    df = df.drop(columns="target")

    print("Descriptive Summary Statistics:")
    print(df.describe())
    print("\nFeatures:", list(df.columns[:-1]))
    print("Target  :", df.columns[-1])

    plt.figure(figsize=(8, 6))
    sns.histplot(df["sepal_length"], kde=True, bins=20, color="blue")
    plt.title("Distribution of Sepal Length")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 6))
    sns.boxplot(x=df["petal_length"], color="green")
    plt.title("Boxplot of Petal Length")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 6))
    sns.kdeplot(df["sepal_width"], fill=True, color="red")
    plt.title("Density Plot of Sepal Width")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x="sepal_length", y="sepal_width", data=df, hue="species")
    plt.title("Sepal Length vs Sepal Width")
    plt.tight_layout()
    plt.show()

    sns.pairplot(df, hue="species")
    plt.show()

    corr_matrix = df.corr(numeric_only=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Heatmap of Numerical Features")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
