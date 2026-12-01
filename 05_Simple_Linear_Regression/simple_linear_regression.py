"""
Aim: Fit a simple linear regression model on a dataset, interpret coefficients,
make predictions, and evaluate performance using R-squared and MSE.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def main() -> None:
    data = load_diabetes()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    print(df.head())

    X = df[["bmi"]]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    print("\nSlope (coefficient):", model.coef_[0])
    print("Intercept          :", model.intercept_)

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"Mean Squared Error : {mse:.4f}")
    print(f"R2 Score           : {r2:.4f}")

    plt.figure(figsize=(8, 6))
    plt.scatter(X_test, y_test, label="Actual")
    plt.plot(X_test, y_pred, color="red", label="Regression line")
    plt.xlabel("BMI (standardized)")
    plt.ylabel("Disease Progression")
    plt.title("Simple Linear Regression: BMI vs Target")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
