"""
Aim: Extend linear regression to multiple features while handling feature selection
and potential multicollinearity using VIF and Lasso regularization.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant


def compute_vif(features: pd.DataFrame) -> pd.DataFrame:
    x_const = add_constant(features)
    return pd.DataFrame(
        {
            "Feature": x_const.columns,
            "VIF": [variance_inflation_factor(x_const.values, i) for i in range(x_const.shape[1])],
        }
    )


def main() -> None:
    diabetes = load_diabetes()
    df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
    df["PROGRESSION"] = diabetes.target
    print(df.head(), "\n")

    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.show()

    X = df.drop(columns=["PROGRESSION"])
    print("VIF with all features:")
    print(compute_vif(X), "\n")

    X = X.drop(columns=["s1", "s2"])
    print("VIF after dropping high-multicollinearity features (s1, s2):")
    print(compute_vif(X), "\n")

    y = df["PROGRESSION"]
    X_scaled = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    print("Features used:", list(X.columns))
    print("Intercept:", model.intercept_)
    print("Coefficients:", model.coef_)

    y_pred = model.predict(X_test)
    print("\nActual vs Predicted (first 5):")
    print(pd.DataFrame({"Actual": y_test, "Predicted": y_pred}).head())
    print(f"R-squared: {r2_score(y_test, y_pred):.4f}")
    print(f"Mean Squared Error (MSE): {mean_squared_error(y_test, y_pred):.4f}")

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, color="blue")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    plt.title("Actual vs Predicted Disease Progression")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.tight_layout()
    plt.show()

    lasso = Lasso(alpha=0.1)
    lasso.fit(X_train, y_train)
    y_pred_lasso = lasso.predict(X_test)
    print("\nLasso Coefficients:", lasso.coef_)
    print(f"Lasso R-squared: {r2_score(y_test, y_pred_lasso):.4f}")
    print(f"Lasso MSE: {mean_squared_error(y_test, y_pred_lasso):.4f}")


if __name__ == "__main__":
    main()
