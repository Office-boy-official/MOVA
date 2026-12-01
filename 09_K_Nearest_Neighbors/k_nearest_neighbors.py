"""
Aim: Implement and demonstrate the k-Nearest Neighbor (k-NN) algorithm by reading
training data from a CSV file, classifying test samples, and printing correct and wrong predictions.
"""

from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def main() -> None:
    data_path = Path(__file__).resolve().parent / "data.csv"
    data = pd.read_csv(data_path)
    X = data.drop(columns=["class"])
    y = data["class"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    wrong = 0
    for i in range(len(X_test)):
        sample = X_test.iloc[i].values
        true_label = y_test.iloc[i]
        predicted_label = y_pred[i]
        status = "Correct" if true_label == predicted_label else "Wrong"
        if status == "Wrong":
            wrong += 1
        print(f"{status:7s}: Sample {i + 1:2d} -> Features: {sample} | True: {true_label} | Predicted: {predicted_label}")

    print(f"\nWrong predictions: {wrong}")
    print(f"Model Accuracy   : {accuracy_score(y_test, y_pred) * 100:.2f}%")

    new_sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=X.columns)
    print(f"\nNew test sample {new_sample.values[0]} -> predicted class: {knn.predict(new_sample)[0]}")


if __name__ == "__main__":
    main()
