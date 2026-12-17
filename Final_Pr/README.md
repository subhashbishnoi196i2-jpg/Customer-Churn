# Customer Churn Prediction

### Telco Customer Churn · Supervised Machine Learning

A complete classification project that uses customer demographics, account information, contracts and service usage to estimate the risk of customer churn. The project compares four machine learning algorithms, evaluates their performance, identifies churn patterns and saves the selected model for future use.

**Python 3.14.2** · **Jupyter Notebook** · **Scikit-learn** · **Imbalanced-learn**

---

## Project at a glance

| Dataset | Customers | Original features | ML task | Target |
| :--- | ---: | ---: | :--- | :--- |
| IBM Telco Customer Churn | 7,043 | 20 predictor columns + 1 target | Binary classification | Churn (Yes / No) |

| Selected model | Recall (churn) | Accuracy | ROC AUC |
| :--- | ---: | ---: | ---: |
| **K-Nearest Neighbours (K=15)** | **79.95%** | **72.32%** | **0.8177** |

> **Business objective:** Identify potential churners early, so a telecom retention team can prioritize outreach. Recall is the primary metric because a false negative represents a missed churner. Precision matters too when outreach resources are limited.

## Table of contents

- [Dataset and exploratory analysis](#dataset-and-exploratory-analysis)
- [Preprocessing and feature engineering](#preprocessing-and-feature-engineering)
- [Model training and evaluation](#model-training-and-evaluation)
- [Error analysis and feature importance](#error-analysis-and-feature-importance)
- [Saved model and predictions](#saved-model-and-predictions)
- [How to run](#how-to-run)
- [Repository structure](#repository-structure)
- [Conclusion and limitations](#conclusion-and-limitations)

## Dataset and exploratory analysis

The project uses the IBM Telco Customer Churn dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`). It includes tenure, contract types, charges, payment methods, internet subscriptions and additional services.

| Target class | Customers | Share |
| :--- | ---: | ---: |
| No churn | 5,174 | 73.46% |
| Churn | 1,869 | 26.54% |
| **Total** | **7,043** | **100%** |

The classes are imbalanced. The notebook also found 11 whitespace entries in `TotalCharges` and no exact duplicate rows.

![Customer churn distribution](screenshots/01_churn_distribution.png)

### Key findings

| Customer segment / comparison | Observed result |
| :--- | :--- |
| Month-to-month contract | 42.71% churn rate |
| One-year contract | 11.27% churn rate |
| Two-year contract | 2.83% churn rate |
| Tenure 0–12 months | 47.44% churn rate |
| Tenure 49–72 months | 9.51% churn rate |
| Mean monthly charges (churn / no churn) | 74.44 / 61.27 |
| Month-to-month, tenure ≤ 12 months, charges above dataset median | 69.95% churn rate |

Customers on short contracts and those in their first year of service show higher observed churn rates. These are associations, not evidence of causation.

![Churn rate by contract type](screenshots/08_churn_by_contract.png)

![Churn rate by tenure](screenshots/09_churn_by_tenure.png)

<details>
<summary>More exploratory data analysis screenshots (8 additional charts)</summary>

| Tenure distribution | Monthly charges |
| :---: | :---: |
| ![Tenure histogram](screenshots/02_tenure_distribution.png) | ![Monthly charges histogram](screenshots/03_monthly_charges_distribution.png) |

| Total charges | Contract distribution |
| :---: | :---: |
| ![Total charges histogram](screenshots/04_total_charges_distribution.png) | ![Contract distribution](screenshots/05_contract_distribution.png) |

| Internet service | Payment methods |
| :---: | :---: |
| ![Internet service distribution](screenshots/06_internet_service_distribution.png) | ![Payment methods](screenshots/07_payment_method_distribution.png) |

| Monthly charges by churn | Correlation heatmap |
| :---: | :---: |
| ![Monthly charges by churn boxplot](screenshots/10_monthly_charges_vs_churn.png) | ![Correlation heatmap](screenshots/11_correlation_heatmap.png) |

</details>

## Preprocessing and feature engineering

```mermaid
flowchart LR
    A[Raw customer data] --> B[Data cleaning and feature engineering]
    B --> C[Stratified 80/20 split]
    C --> D[Fit preprocessor on training data]
    D --> E[SMOTE on training data]
    E --> F[Train four classifiers]
    C --> G[Transform untouched test split]
    F --> H[Evaluate and compare]
    G --> H
    H --> I[Save selected pipeline]
```

- Removed the unique `customerID` identifier.
- Converted `TotalCharges` to numeric and imputed missing values with the training-set median.
- Created `tenure_group`, `num_services` and `AutoPay`.
- Applied binary and ordinal encoding, plus one-hot encoding for multi-category features.
- Standardized the numerical charges, tenure and service counts.
- Split the data into 5,634 training and 1,409 testing records (stratified, `random_state=42`).
- Applied SMOTE to the training data only, producing 8,278 training rows; no oversampling was performed on the test set.
- Used validation data or cross-validation to tune the models, fitting preprocessing and SMOTE within the relevant training partition.

| Class | Before SMOTE | After SMOTE |
| :--- | ---: | ---: |
| No churn | 4,139 | 4,139 |
| Churn | 1,495 | 4,139 |

![Class distributions before and after SMOTE](screenshots/12_smote_class_balance.png)

The notebook also compares Decision Tree with class weighting against SMOTE at the same selected depth. Class Weight achieved **78.88%** recall versus **74.33%** for SMOTE in that specific comparison. KNN has no native `class_weight` parameter, so the comparison was conducted with Decision Tree.

![Decision Tree class weighting and SMOTE comparison](screenshots/27_class_weight_vs_smote.png)

## Model training and evaluation

| Algorithm | Parameters used in final comparison |
| :--- | :--- |
| K-Nearest Neighbours | `n_neighbors=15` (validation F1 selection) |
| Gaussian Naive Bayes | Default parameters |
| Support Vector Machine | RBF kernel, `C=0.1`, `gamma="scale"` |
| Decision Tree | `max_depth=6`, `class_weight="balanced"` |

### Actual test-set results

The following measurements are taken from the executed notebook, with churn treated as the positive class.

| Model | Accuracy | Precision | Recall | F1 score | ROC AUC | Training time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **KNN (selected)** | 72.32% | 48.70% | **79.95%** | 0.6053 | 0.8177 | **0.0111** |
| Gaussian Naive Bayes | 72.46% | 48.86% | **79.95%** | 0.6065 | 0.8161 | 0.0176 |
| SVM | **74.80%** | **51.71%** | 77.01% | **0.6187** | 0.8259 | 29.7299 |
| Decision Tree | 74.45% | 51.29% | 74.33% | 0.6070 | **0.8265** | 0.0612 |

![Formatted model results from the notebook](screenshots/31_model_results_table.png)

The notebook selects KNN as the first model in its recall-sorted results; Naive Bayes ties KNN on recall and has slightly better precision and F1. SVM achieves the highest accuracy, precision and F1, while Decision Tree has the highest ROC AUC. KNN has very short recorded fit time, but these timings are machine-specific and do not measure prediction latency. A final deployment decision would consider the costs of false alarms, calibration and latency.

### ROC curve comparison

![ROC curves for four classifiers](screenshots/28_combined_roc_curves.png)

### Precision and recall comparison

![Precision and recall by classifier](screenshots/29_precision_recall_comparison.png)

### Selected model confusion matrix

![KNN confusion matrix](screenshots/14_knn_confusion_matrix.png)

<details>
<summary>All individual model plots and hyperparameter tuning screenshots</summary>

**K-Nearest Neighbours**

| K value vs F1 | ROC curve |
| :---: | :---: |
| ![KNN hyperparameter tuning](screenshots/13_knn_hyperparameter_tuning.png) | ![KNN ROC curve](screenshots/15_knn_roc_curve.png) |

**Gaussian Naive Bayes**

| Confusion matrix | ROC curve |
| :---: | :---: |
| ![Naive Bayes confusion matrix](screenshots/16_naive_bayes_confusion_matrix.png) | ![Naive Bayes ROC curve](screenshots/17_naive_bayes_roc_curve.png) |

**Support Vector Machine**

| Baseline confusion matrix | C value vs F1 |
| :---: | :---: |
| ![SVM baseline confusion matrix](screenshots/18_svm_baseline_confusion_matrix.png) | ![SVM hyperparameter tuning](screenshots/19_svm_hyperparameter_tuning.png) |

| Final confusion matrix | ROC curve |
| :---: | :---: |
| ![SVM confusion matrix](screenshots/20_svm_confusion_matrix.png) | ![SVM ROC curve](screenshots/21_svm_roc_curve.png) |

**Decision Tree**

| Baseline confusion matrix | Depth vs F1 |
| :---: | :---: |
| ![Decision Tree baseline confusion matrix](screenshots/22_decision_tree_baseline_confusion_matrix.png) | ![Decision Tree depth tuning](screenshots/24_decision_tree_depth_tuning.png) |

![Decision Tree classifier visualization](screenshots/23_decision_tree_visualization.png)

![Final Decision Tree confusion matrix](screenshots/25_decision_tree_confusion_matrix.png)

</details>

## Error analysis and feature importance

### False negatives

The selected KNN model missed **75 out of 374** actual churners in the test set. Compared with all test-set churners, missed customers tended to have longer tenure, lower average monthly charges and a greater share of one-year and two-year contracts.

![False-negative profile](screenshots/32_false_negative_profile.png)

### Decision Tree feature importance

The five most influential features in the final tree are:

| Feature | Importance |
| :--- | ---: |
| Month-to-month contract | 0.5852 |
| Tenure | 0.1132 |
| Fiber optic internet | 0.0895 |
| Monthly charges | 0.0679 |
| Two-year contract | 0.0395 |

![Top five Decision Tree features](screenshots/30_top_5_feature_importances.png)

[See the top 15 features chart](screenshots/26_top_15_feature_importances.png)

Feature importance reflects the trained tree's split decisions rather than causal importance.

**Business recommendations**

- Prioritize onboarding and retention support for newer customers.
- Consider suitable long-term contracts for month-to-month customers.
- Investigate service quality and affordability for higher-charge customers.
- Pay attention to longer-tenure customers who may be missed by the selected model.

## Saved model and predictions

The notebook combines its fitted `ColumnTransformer` and selected KNN estimator into an sklearn `Pipeline`, saves it as `churn_model.pkl` with Joblib and reloads it to predict five sample customers. Reloaded test Accuracy and Recall match the original KNN scores.

![Sample predictions from the reloaded model](screenshots/33_sample_predictions.png)

The pipeline expects the manually engineered and encoded feature columns from the notebook (not the original raw CSV schema). Apply those feature engineering steps before calling `predict()` or `predict_proba()` for new customers.

## How to run

1. Download or clone the project repository.
2. Place the original Telco churn CSV in the same folder as the notebook.
3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

   If you have not yet generated the requirements file, the dependencies are:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib notebook
   ```

4. Open Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open `CustomerChurn_SupervisedLearning.ipynb` (rename the supplied notebook to this name if needed), then run the cells from top to bottom. The notebook creates `churn_model.pkl`.

The saved notebook used Python 3.14.2, scikit-learn 1.9.1 and imbalanced-learn 0.14.2. Use the project's original dependency versions when reproducing its results.

## Repository structure

```text
telco-churn-supervised-learning/
├── CustomerChurn_SupervisedLearning.ipynb
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── churn_model.pkl
├── requirements.txt
├── summary_report.md
├── README.md
└── screenshots/
    ├── 01_churn_distribution.png
    ├── ...
    ├── 31_model_results_table.png
    ├── 32_false_negative_profile.png
    └── 33_sample_predictions.png
```

The README and screenshot archive is designed to be extracted into the root of that repository, alongside the notebook and other submission files. The screenshots comprise 30 original plots extracted from the executed notebook and three formatted renderings of its saved result tables.

## Conclusion and limitations

This project demonstrates a supervised learning workflow from dataset inspection and feature engineering to model comparison and model persistence. The selected KNN successfully detects most churners in the held-out test split. KNN and Naive Bayes tie on recall, and the other algorithms perform better on certain evaluation metrics, so the result is a business trade-off.

The model was selected by test recall for this practical assignment. Independent evaluation data would be needed for an unbiased estimate of deployment performance. SMOTE interpolated the encoded features, and predicted probabilities after oversampling should not be assumed to be calibrated churn risks. Future improvements could include probability calibration, more representative data, validation of latency and a retention dashboard.

---

**Academic project — Supervised Learning / Customer Churn Prediction**
