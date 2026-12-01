"""
Aim: Verify the deployed FastAPI prediction endpoint by sending sample HTTP POST requests.
"""

import requests


def main() -> None:
    url = "http://127.0.0.1:8000/predict/"
    samples = [
        {"sepal_length": 9.0, "sepal_width": 9.0, "petal_length": 0.0, "petal_width": 9.0},
        {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
        {"sepal_length": 6.5, "sepal_width": 3.0, "petal_length": 5.5, "petal_width": 2.0},
    ]

    for sample in samples:
        response = requests.post(url, json=sample, timeout=10)
        print(f"{sample} -> {response.status_code} {response.json()}")


if __name__ == "__main__":
    main()
