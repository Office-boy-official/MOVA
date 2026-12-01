"""
Aim: Implement and demonstrate a Naive Bayes classifier on a sample dataset
and classify a test sample.
"""

import pandas as pd


def main() -> None:
    data = {
        "Age": ["<=30", "<=30", "31-40", "31-40", ">40", ">40", "<=30", ">40", "31-40", "<=30"],
        "Income": ["High", "Low", "High", "Low", "High", "Low", "High", "Low", "High", "Low"],
        "Buys Product": ["No", "Yes", "Yes", "No", "Yes", "Yes", "Yes", "No", "No", "Yes"],
    }
    df = pd.DataFrame(data)

    df["Age"] = df["Age"].map({"<=30": 0, "31-40": 1, ">40": 2})
    df["Income"] = df["Income"].map({"Low": 0, "High": 1})
    df["Buys Product"] = df["Buys Product"].map({"No": 0, "Yes": 1})

    print("Encoded Dataset:")
    print(df)

    prior_yes = df["Buys Product"].sum() / len(df)
    prior_no = 1 - prior_yes

    yes_df = df[df["Buys Product"] == 1]
    no_df = df[df["Buys Product"] == 0]

    prob_age_yes = yes_df["Age"].value_counts(normalize=True).to_dict()
    prob_age_no = no_df["Age"].value_counts(normalize=True).to_dict()
    prob_income_yes = yes_df["Income"].value_counts(normalize=True).to_dict()
    prob_income_no = no_df["Income"].value_counts(normalize=True).to_dict()

    def predict(age: int, income: int) -> str:
        p_yes = prior_yes * prob_age_yes.get(age, 0) * prob_income_yes.get(income, 0)
        p_no = prior_no * prob_age_no.get(age, 0) * prob_income_no.get(income, 0)
        print(f"\nPosterior Score(Yes) = {p_yes:.4f} | Score(No) = {p_no:.4f}")
        return "Yes" if p_yes > p_no else "No"

    prediction = predict(age=1, income=1)
    print("Predicted class for (Age='31-40', Income='High'):", prediction)


if __name__ == "__main__":
    main()
