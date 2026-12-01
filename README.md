# Machine Learning Practicals & Projects

A clean, production-structured collection of **22 Machine Learning practicals and mini-projects** covering the complete workflow from data cleaning, exploratory data analysis, and classical supervised/unsupervised algorithms to Bayesian inference, Generative Adversarial Networks (GANs), and REST API model deployment with FastAPI.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Model%20Serving-009688?logo=fastapi&logoColor=white)

---

## One-Time Installation (All Practicals & Dependencies)

Install every dependency required for all **22 Machine Learning practicals and projects** in a single one-time setup.

### Option A: Complete One-Time Setup via `requirements.txt` (Recommended)

**Windows (PowerShell):**
```powershell
git clone https://github.com/Office-boy-official/ML.git
cd ML
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone https://github.com/Office-boy-official/ML.git
cd ML
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: All Libraries Used in This Repository (Direct Copy-Paste)

| Library | Purpose | Used In Practicals |
|---|---|---|
| `numpy` | Numerical arrays and matrix math | 03, 11, 15, 16, 17, 19, 20, 21 |
| `pandas` | Tabular data loading and manipulation | 01, 03, 04, 05, 06, 09, 12, 13, 14, 22 |
| `matplotlib` | Charts, boundaries, and training plots | 01, 02, 05, 06, 07, 08, 10, 11, 12, 13, 16, 17, 20, 21 |
| `seaborn` | Statistical visualizations and heatmaps | 01, 02, 06, 16, 20 |
| `scipy` | Multivariate normal distributions and stats | 16, 20 |
| `scikit-learn` | Classical ML models, preprocessing, CV, tuning | 02, 03, 05, 06, 07, 08, 09, 10, 11, 12, 13, 17, 18, 19, 22 |
| `statsmodels` | Variance Inflation Factor (VIF) diagnostics | 06 |
| `xgboost` | Gradient boosted decision trees | 13 |
| `hmmlearn` | Hidden Markov Models | 15 |
| `tensorflow` | Neural networks and GAN training (Keras) | 21 |
| `fastapi` | REST API framework for model serving | 22 |
| `uvicorn` | ASGI server for running FastAPI | 22 |
| `pydantic` | Request payload schema validation | 22 |
| `requests` | HTTP client for testing the API endpoint | 22 |
| `joblib` | Model serialization and loading | 22 |

**Direct Copy-Paste (Install All Libraries One-Time):**

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn statsmodels xgboost hmmlearn tensorflow fastapi uvicorn pydantic requests joblib
```

**Or copy-paste individually:**

```bash
pip install numpy
pip install pandas
pip install matplotlib
pip install seaborn
pip install scipy
pip install scikit-learn
pip install statsmodels
pip install xgboost
pip install hmmlearn
pip install tensorflow
pip install fastapi
pip install uvicorn
pip install pydantic
pip install requests
pip install joblib
```

---

## Table of Contents

- [One-Time Installation (All Practicals & Dependencies)](#one-time-installation-all-practicals--dependencies)
- [Practicals & Projects Directory](#practicals--projects-directory)
- [API Deployment Guide (Project 22)](#api-deployment-guide-project-22)
- [Project Notes](#project-notes)

---

## Practicals & Projects Directory

Every folder is organized in sequential order and named after its topic. Each script contains its **Aim** at the top and runs standalone from either the repository root or inside its own folder.

| # | Practical / Project | Category | Libraries | Aim | Run Command |
|---|---|---|---|---|---|
| 01 | [Data Cleaning](./01_Data_Cleaning) | Data Pre-processing | `pandas`, `matplotlib`, `seaborn` | Load a CSV dataset, handle missing values, inconsistent formatting, and outliers. | `python 01_Data_Cleaning/data_cleaning.py` |
| 02 | [Exploratory Data Analysis (Iris)](./02_Exploratory_Data_Analysis_Iris) | Data Pre-processing | `scikit-learn`, `matplotlib`, `seaborn` | Compute summary statistics, create univariate/bivariate visualizations, and identify features and target. | `python 02_Exploratory_Data_Analysis_Iris/eda_iris.py` |
| 03 | [Data Preprocessing](./03_Data_Preprocessing) | Data Pre-processing | `numpy`, `pandas`, `scikit-learn` | Apply missing-value imputation, label encoding, standard/min-max scaling, and binarization. | `python 03_Data_Preprocessing/data_preprocessing.py` |
| 04 | [FIND-S Algorithm](./04_Find_S_Algorithm) | Hypothesis Testing | `pandas` | Implement FIND-S to learn the most specific hypothesis from CSV training samples. | `python 04_Find_S_Algorithm/find_s_algorithm.py` |
| 05 | [Simple Linear Regression](./05_Simple_Linear_Regression) | Linear Models | `pandas`, `scikit-learn`, `matplotlib` | Fit single-feature linear regression, interpret coefficients, and evaluate MSE and R². | `python 05_Simple_Linear_Regression/simple_linear_regression.py` |
| 06 | [Multiple Linear Regression](./06_Multiple_Linear_Regression) | Linear Models | `pandas`, `scikit-learn`, `statsmodels`, `matplotlib`, `seaborn` | Fit multi-feature regression with VIF multicollinearity handling and Lasso feature selection. | `python 06_Multiple_Linear_Regression/multiple_linear_regression.py` |
| 07 | [Regularized Linear Models](./07_Regularized_Linear_Models) | Linear Models | `scikit-learn`, `matplotlib` | Implement and compare Ridge, Lasso, and ElasticNet regression models. | `python 07_Regularized_Linear_Models/regularized_linear_models.py` |
| 08 | [Logistic Regression](./08_Logistic_Regression) | Discriminative Models | `scikit-learn`, `matplotlib` | Perform binary classification and evaluate accuracy, precision, recall, and ROC-AUC. | `python 08_Logistic_Regression/logistic_regression.py` |
| 09 | [K-Nearest Neighbors (k-NN)](./09_K_Nearest_Neighbors) | Discriminative Models | `pandas`, `scikit-learn` | Build a k-NN classifier from CSV data and report correct, wrong, and new sample predictions. | `python 09_K_Nearest_Neighbors/k_nearest_neighbors.py` |
| 10 | [Decision Tree Classifier](./10_Decision_Tree_Classifier) | Discriminative Models | `scikit-learn`, `matplotlib` | Build a Decision Tree, tune `max_depth` to prevent overfitting, and visualize the tree. | `python 10_Decision_Tree_Classifier/decision_tree_classifier.py` |
| 11 | [Support Vector Machine (SVM)](./11_Support_Vector_Machine) | Discriminative Models | `numpy`, `scikit-learn`, `matplotlib` | Train an SVM classifier, compute metrics, and plot the linear decision boundary. | `python 11_Support_Vector_Machine/support_vector_machine.py` |
| 12 | [Random Forest Classifier](./12_Random_Forest_Classifier) | Discriminative Models | `pandas`, `scikit-learn`, `matplotlib` | Train Random Forest ensembles across tree counts and feature sampling vs. Decision Tree. | `python 12_Random_Forest_Classifier/random_forest_classifier.py` |
| 13 | [Gradient Boosting & XGBoost](./13_Gradient_Boosting_XGBoost) | Discriminative Models | `pandas`, `scikit-learn`, `xgboost`, `matplotlib` | Tune XGBoost (and scikit-learn GBM) with GridSearchCV and inspect feature importance. | `python 13_Gradient_Boosting_XGBoost/xgboost_classifier.py` |
| 14 | [Naive Bayes Classifier](./14_Naive_Bayes_Classifier) | Generative Models | `pandas` | Implement a Naive Bayes classifier from prior and conditional probabilities. | `python 14_Naive_Bayes_Classifier/naive_bayes_classifier.py` |
| 15 | [Hidden Markov Model (HMM)](./15_Hidden_Markov_Model) | Generative Models | `numpy`, `hmmlearn` | Learn hidden states from discrete observation sequences using `hmmlearn`. | `python 15_Hidden_Markov_Model/hidden_markov_model.py` |
| 16 | [Bayesian Linear Regression](./16_Bayesian_Linear_Regression) | Probabilistic Models | `numpy`, `scipy`, `matplotlib`, `seaborn` | Compute closed-form prior/posterior distributions and predictive uncertainty intervals. | `python 16_Bayesian_Linear_Regression/bayesian_linear_regression.py` |
| 17 | [Gaussian Mixture Model (GMM)](./17_Gaussian_Mixture_Model) | Probabilistic Models | `numpy`, `scikit-learn`, `matplotlib` | Perform density estimation and unsupervised clustering with Gaussian Mixture Models. | `python 17_Gaussian_Mixture_Model/gaussian_mixture_model.py` |
| 18 | [Cross-Validation](./18_Cross_Validation) | Model Evaluation | `scikit-learn` | Compare k-Fold, Stratified k-Fold, LOOCV, and Time-Series Split evaluation strategies. | `python 18_Cross_Validation/cross_validation.py` |
| 19 | [Hyperparameter Tuning](./19_Hyperparameter_Tuning) | Model Evaluation | `numpy`, `scikit-learn` | Optimize Random Forest hyperparameters using GridSearchCV and RandomizedSearchCV. | `python 19_Hyperparameter_Tuning/hyperparameter_tuning.py` |
| 20 | [Bayesian Learning & Inference](./20_Bayesian_Learning_Inference) | Bayesian Learning | `numpy`, `scipy`, `matplotlib`, `seaborn` | Perform posterior inference, 95% credible intervals, and sequential Bayesian updating. | `python 20_Bayesian_Learning_Inference/bayesian_learning_inference.py` |
| 21 | [Generative Adversarial Network (GAN)](./21_Generative_Adversarial_Network) | Deep Generative Models | `numpy`, `tensorflow`, `matplotlib` | Train a Generator and Discriminator network to synthesize 1-D Gaussian samples. | `python 21_Generative_Adversarial_Network/generative_adversarial_network.py` |
| 22 | [ML Model API Deployment](./22_ML_Model_API_Deployment) | Model Deployment | `pandas`, `scikit-learn`, `joblib`, `fastapi`, `uvicorn`, `pydantic`, `requests` | Train an Iris Random Forest model and deploy predictions via a FastAPI REST service. | See [API Deployment Guide](#api-deployment-guide-project-22) |

---

## API Deployment Guide (Project 22)

Run the three steps below from inside `22_ML_Model_API_Deployment`:

```bash
cd 22_ML_Model_API_Deployment
```

1. **Train and save the model (`trained_model.joblib`):**
   ```bash
   python train.py
   ```
2. **Start the FastAPI server:**
   ```bash
   uvicorn main:app --reload
   ```
   Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

3. **Test the `/predict/` endpoint (in a second terminal):**
   ```bash
   python test_api.py
   ```
   Or using `curl`:
   ```bash
   curl -X POST "http://127.0.0.1:8000/predict/" \
     -H "Content-Type: application/json" \
     -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
   ```

---

## Project Notes

- **Offline Ready:** Datasets (`Iris`, `Diabetes`, and synthetic generators) are provided by `scikit-learn`, and CSV datasets for Practicals `01`, `04`, and `09` are included directly in their folders.
- **Alternative GBM Script:** `13_Gradient_Boosting_XGBoost/gradient_boosting_classifier.py` is also included alongside `xgboost_classifier.py` using scikit-learn's `GradientBoostingClassifier`.
- **Visualizations:** Scripts displaying Matplotlib/Seaborn figures open plot windows interactively (`plt.show()`). Close a plot window to proceed to the next figure or finish execution.
