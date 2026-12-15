# Telco Customer Churn Prediction (CM2604 Machine Learning Coursework)

Predicting whether a telecom customer will leave (churn) using **K-Nearest Neighbours**, **Logistic Regression** and **Random Forest**.

Finding likely churners early lets a company contact them before they leave. Only 26.5% of customers in this dataset churn, so the models are compared on F1, precision, recall and ROC-AUC, not just accuracy.

## Dataset
- Source: [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), IBM sample data
- Size: 7,043 customers, 21 columns
- Target: `Churn` (Yes / No)
- Features: customer details, services used, contract type, payment method and charges
- Raw file: `data/Telco-Customer-Churn.csv`

## Main findings from the data
![Churn rate by category](outputs/eda/04_churn_rate_by_category.png)

- **Contract** is the strongest signal: 42.7% of month-to-month customers churn, but only 2.8% on two-year contracts.
- **Fibre optic** (41.9%) and **electronic cheque** (45.3%) customers churn more than others.
- Customers without tech support or online security churn at almost three times the rate of those with it.
- Almost half of customers in their first year leave.

## Method
1. **Clean:** fill 11 blank `TotalCharges` values with 0 (customers not billed yet) and remove `customerID`.
2. **Split:** 80% train, 20% test, stratified by churn.
3. **Preprocess:** scale numeric features and one-hot encode categorical features. `gender` is left out of the models.
4. **Train** each model in two settings:
   - **A (baseline):** default hyperparameters (Logistic Regression uses the `liblinear` solver with 1,000 iterations), no class balancing
   - **B (tuned):** SMOTE and grid search with 5-fold cross-validation, scored by F1
5. **Evaluate** on the test set, then check fairness by gender and age group.

Scaling, encoding and SMOTE are inside the pipeline, so they are fitted on training data only. This prevents data leakage.

## Results (test set)
| Model | Setting | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| KNN | Baseline | 0.758 | 0.546 | 0.521 | 0.534 | 0.779 |
| KNN | Tuned | 0.720 | 0.483 | 0.791 | 0.600 | 0.821 |
| Logistic Regression | Baseline | 0.805 | 0.656 | 0.556 | 0.602 | 0.842 |
| Logistic Regression | Tuned | 0.740 | 0.507 | 0.797 | 0.620 | 0.840 |
| Random Forest | Baseline | 0.781 | 0.609 | 0.495 | 0.546 | 0.815 |
| **Random Forest (selected)** | **Tuned** | **0.767** | **0.546** | **0.719** | **0.621** | **0.840** |

- Random Forest was selected by cross-validation F1 (0.635). Logistic Regression was very close (0.632), so the two are practically tied.
- SMOTE and tuning raised recall and F1 for every model, but lowered precision and accuracy.

![ROC curves](outputs/results/roc_curves.png)

### Best hyperparameters
| Model | Values |
|---|---|
| KNN | k = 29, Manhattan distance, uniform weights |
| Logistic Regression | C = 0.1, L1 penalty |
| Random Forest | 300 trees, max depth 10, min 5 samples per leaf, log2 features |

### Fairness check
The selected model flags women (34.8%) and men (35.2%) at similar rates. The larger gap is by age: recall is 0.827 for senior citizens and 0.681 for other customers.

## How to run
Developed with Python 3.11.

```bash
git clone https://github.com/DulithAthukorala/CM2604-ml-coursework.git
cd CM2604-ml-coursework
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
jupyter notebook churn_prediction.ipynb
```
Then choose **Run > Run All Cells**. It takes about two minutes. The random seed is fixed at 42, so the results can be reproduced.

## Structure
| Path | Purpose |
|---|---|
| `churn_prediction.ipynb` | All code: cleaning, EDA, preprocessing, training, evaluation, fairness check |
| `data/` | Raw dataset |
| `outputs/eda/` | Data exploration charts |
| `outputs/results/` | Metrics, best hyperparameters, confusion matrices, ROC curves, feature importance |
| `requirements.txt` | Python packages and versions |
