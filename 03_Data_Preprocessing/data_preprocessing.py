"""
Aim: Create or explore datasets to apply data pre-processing routines including
missing value imputation, label encoding, scaling, and binarization.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import Binarizer, LabelEncoder, MinMaxScaler, StandardScaler


def main() -> None:
    data = {
        "Numerical_Column": [10, 20, 30, 40, 50],
        "Categorical_Column": ["Low", "Medium", "High", "Medium", "Low"],
        "Binary_Column": [1, 0, 1, 0, 1],
    }
    df = pd.DataFrame(data)

    df.loc[1, "Numerical_Column"] = np.nan
    df["Numerical_Column"] = df["Numerical_Column"].fillna(df["Numerical_Column"].mean())

    label_encoder = LabelEncoder()
    df["Categorical_Column_Encoded"] = label_encoder.fit_transform(df["Categorical_Column"])

    standard_scaler = StandardScaler()
    df["Numerical_Scaled"] = standard_scaler.fit_transform(df[["Numerical_Column"]])

    min_max_scaler = MinMaxScaler()
    df["Numerical_MinMax_Scaled"] = min_max_scaler.fit_transform(df[["Numerical_Column"]])

    binarizer = Binarizer(threshold=25)
    df["Numerical_Binarized"] = binarizer.fit_transform(df[["Numerical_Column"]])

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print(df)


if __name__ == "__main__":
    main()
