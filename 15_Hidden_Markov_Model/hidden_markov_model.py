"""
Aim: Implement a Hidden Markov Model (HMM) using hmmlearn to learn hidden weather
states from discrete observation sequences and predict states for new observations.
"""

import numpy as np
from hmmlearn import hmm


def main() -> None:
    # Observations: 0 = No Umbrella, 1 = Umbrella
    observations = np.array([[0], [0], [1], [1], [0], [1], [0], [1]])

    model = hmm.CategoricalHMM(n_components=2, n_iter=1000, random_state=42)
    model.fit(observations)

    predicted_states = model.predict(observations)
    print("Predicted Hidden States:")
    print(predicted_states)

    print("\nStart Probabilities:")
    print(model.startprob_)
    print("\nTransition Matrix:")
    print(model.transmat_)
    print("\nEmission Matrix:")
    print(model.emissionprob_)

    new_observations = np.array([[0], [1], [1]])
    print("\nPredicted Hidden States for New Observations [0, 1, 1]:")
    print(model.predict(new_observations))


if __name__ == "__main__":
    main()
