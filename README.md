# BNPL Default Risk Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CodedByShaima/BNPL-default-risk/blob/main/notebooks/BNPL_Default_Risk.ipynb)

**Can we tell which Buy Now, Pay Later customers are at high risk of default?**

Course project (IS316) that classifies customers into Low, Medium or High default risk.

## Inspiration
BNPL makes it easy to split purchases into smaller payments, but some customers take on more than they can repay. We explore whether customer data can help flag that risk early.

## Results
Evaluated on a stratified 20% test set (2,000 customers).

| Model | Accuracy | Macro F1 | High-risk recall |
|---|---|---|---|
| **Logistic Regression (selected)** | 94.30% | 0.8652 | **92.31%** |
| Random Forest | 96.35% | 0.8714 | 87.50% |
| Gradient Boosting | 96.45% | 0.8647 | 87.50% |

Predicting "Low" for everyone would already give 88% accuracy, so we focus on Macro F1 and High-risk recall. Logistic Regression was selected because it caught the most High-risk customers (96 of 104).

![Confusion matrices](figures/confusion_matrices.png)

## Key findings
- Average credit score: Low 675, Medium 590, High 569.
- High-risk customers tend to have lower income and higher BNPL debt.
- 36.6% of unemployed customers are High risk, compared with 0.6% of employed customers.
- Shopping category shows little relationship with risk.

![Model comparison](figures/model_comparison.png)

## Dataset
[`6.BNPL_dataset.csv`](data/raw/6.BNPL_dataset.csv): 10,100 rows and 11 columns. Target: `Default_Risk`.

## Method
1. Remove 100 duplicate rows, standardize category labels and mark invalid values as missing.
2. Split 80/20, stratified by risk class.
3. Impute, scale and encode using training data only.
4. Add `Debt_Per_Loan` and `Debt_to_Income_Ratio`.
5. Train and compare three models.

## How to run
**Notebook:** click **Open in Colab**, then **Runtime > Run all**.

**Demo (Streamlit):**

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Repository structure

```
app/         Streamlit demo
data/        raw and processed data
docs/        landing page (English and Arabic)
figures/     charts
notebooks/   analysis and models
reports/     final report and cleaning notes
```

## Report
[Final report (PDF)](reports/Group6_FinalReport.pdf)

## Team
- Shaima Kassim
- Haya Al-Qarni
- Hana Aldawoud
- Ghayah AL-Faleh

## Limitations
- How the risk labels were created and when the features were recorded is not documented, so target leakage cannot be ruled out.
- Models were compared and selected on a single test split.
- Not suitable for real lending decisions without further validation.

## Tools
Python, pandas, NumPy, Matplotlib, Seaborn, SciPy, scikit-learn, Google Colab
