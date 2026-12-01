"""
Aim: Implement and demonstrate the FIND-S algorithm for finding the most specific
hypothesis based on training data samples read from a CSV file.
"""

from pathlib import Path
import pandas as pd


def find_s_algorithm(data: pd.DataFrame) -> list[str]:
    features = data.iloc[:, :-1].values
    target = data.iloc[:, -1].values
    hypothesis = ["phi"] * features.shape[1]

    for i, row in enumerate(features):
        if target[i] == "Yes":
            for j in range(len(hypothesis)):
                if hypothesis[j] == "phi":
                    hypothesis[j] = row[j]
                elif hypothesis[j] != row[j]:
                    hypothesis[j] = "?"
    return hypothesis


def main() -> None:
    data_path = Path(__file__).resolve().parent / "training_data.csv"
    if not data_path.exists():
        sample_data = {
            "Sky": ["Sunny", "Sunny", "Rainy", "Sunny", "Sunny"],
            "AirTemp": ["Warm", "Warm", "Cold", "Warm", "Warm"],
            "Humidity": ["Normal", "High", "High", "High", "Normal"],
            "Wind": ["Strong", "Strong", "Strong", "Strong", "Strong"],
            "Water": ["Warm", "Warm", "Warm", "Cool", "Warm"],
            "Forecast": ["Same", "Same", "Change", "Same", "Same"],
            "EnjoySport": ["Yes", "Yes", "No", "Yes", "Yes"],
        }
        pd.DataFrame(sample_data).to_csv(data_path, index=False)

    training_data = pd.read_csv(data_path)
    print("Training Data:")
    print(training_data)

    final_hypothesis = find_s_algorithm(training_data)
    print("\nFinal Specific Hypothesis:", final_hypothesis)


if __name__ == "__main__":
    main()
