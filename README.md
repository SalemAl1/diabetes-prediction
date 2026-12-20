# Diabetes Prediction Using Machine Learning

## Overview

This project predicts whether a person has diabetes from 21 health and lifestyle indicators (blood pressure, BMI, age, self-rated general health, and others). It is a binary classification task on the balanced CDC BRFSS 2015 health indicators dataset (70,692 rows, target `Diabetes_binary`).

The notebook covers data understanding, cleaning, exploratory analysis, preprocessing, feature selection, seven models (three individual models and four ensembles), hyperparameter tuning, evaluation and feature importance.

## Main results

| Model | Accuracy | Recall | AUC |
|---|---|---|---|
| Logistic Regression | 0.745 | 0.773 | 0.817 |
| Random Forest | 0.746 | 0.797 | 0.820 |
| Tuned Gradient Boosting (best) | 0.750 | 0.801 | 0.824 |

Ensembles improved on the single models only slightly, because the features carry limited signal. See the report for the full comparison and discussion.

## Project structure

```
diabetes-prediction/
├── app.ipynb                  # the full analysis (run top to bottom)
├── diabetes_binary_5050split_health_indicators_BRFSS2015.csv   # original dataset
├── requirements.txt                         # Python dependencies
├── README.md
├── report/                                  # project report and slides
└── outputs/                                 # created when the notebook runs
```

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/SalemAl1/diabetes-prediction.git
cd diabetes-prediction
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

## Running the notebook

```bash
jupyter notebook app.ipynb
```

Then choose **Kernel > Restart & Run All**. The first cell holds all imports and two settings, `FILE_PATH` and `TARGET`. To use another dataset with the same structure (numeric columns, binary target), change those two lines. The full run takes a few minutes; the slowest steps are KNN, Gradient Boosting and the hyperparameter search.

## Outputs

Running the notebook creates an `outputs/` folder with:

- `cleaned_dataset.csv` and `cleaned_dataset.xlsx`: the cleaned data
- `model_results.csv`: evaluation metrics for all models
- `feature_importance.csv`: importance of each feature
- chart images (EDA, correlation heatmap, confusion matrix and ROC, feature importance)

The trained model (`best_gradient_boosting.joblib`) and its feature order (`feature_columns.joblib`) are saved next to the notebook. To use the model:

```python
import joblib
model = joblib.load("best_gradient_boosting.joblib")
columns = joblib.load("feature_columns.joblib")
# new_data must contain these columns, in this order
prediction = model.predict(new_data[columns])
```

## Reproducibility

- Random seed 42 for the train/test split, the models and the hyperparameter search.
- Stratified 80/20 split; the scaler and feature selection are fitted on the training set only, so nothing leaks from the test set.
- All cleaning and preprocessing decisions are explained in the notebook and in the report.

## Dataset

CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015, balanced 50/50 version (`diabetes_binary_5050split_health_indicators_BRFSS2015.csv`).