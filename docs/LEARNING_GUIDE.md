# RetentionIQ — Customer churn prediction
## Business problem
Customer-service teams need a way to prioritize customers for human review. IBM's public Telco Churn sample contains 7,043 fictional customer records, not a live business.
## Verified evidence
Published held-out test: Logistic Regression; ROC-AUC 0.8321, average precision 0.6232, accuracy 76.01%, precision 53.38%, recall 75.94%, F1 0.6269. Confusion matrix: TN 787, FP 248, FN 90, TP 284. Validation-selected threshold is 0.5643. Test scores are not production guarantees.
## Architecture
IBM CSV → data cleaning → stratified 60/20/20 split → independent preprocessing pipelines → model comparison on validation average precision → threshold selection on validation F1 → untouched test → saved model → interactive scoring.
## Technology and why
Python/Pandas for cleaning and features; NumPy for numerical work; scikit-learn for imputation, one-hot encoding, scaling, Logistic Regression, Random Forest and HistGradientBoosting; joblib for saving/loading a trusted local fitted pipeline; SQLite for analysis; Streamlit and Plotly for risk simulation and charts.
## Dashboard interpretation
Executive overview: test metrics and confusion matrix. Customer insights: observed churn and group counts, not causal drivers. Evaluation: compare validation score and inspect test threshold sensitivity without choosing a model on test. Risk simulator: score a fictional customer profile using the pipeline; output is a class-weighted model score, not a guaranteed probability. Batch scoring: CSV must include correct feature schema; avoid real personal information. Explainability: permutation importance estimates predictive importance, not causal effects. Learning: reproduce workflow.
## Why the metrics matter
ROC-AUC measures ranking across thresholds; average precision summarizes PR ranking for a minority class; recall measures fraction of churners flagged; precision measures fraction of flagged customers who actually churned; F1 balances the two. A threshold trades precision against recall. Calibration and cost analysis would be needed before operational use.
## Reproduce
python download_data.py; python train.py; streamlit run app.py. Inspect outputs/model_metrics.json, outputs/permutation_importance.csv and outputs/test_predictions.csv. Never load untrusted joblib files.
## Interview checklist
1. Why split validation from test? 2. Why fit preprocessing inside a pipeline? 3. Why use average precision for selection? 4. Why not optimize accuracy alone? 5. What is data leakage? 6. Why are probability calibration and fairness important?
## Best career alignment
Predictive Analytics Analyst, Data Scientist, CRM Analyst, Customer Experience Analyst, junior ML Analyst.
## Practice
Build logistic regression yourself; reproduce metrics and confusion matrix; explain feature encoding, change a fictional profile, export scores, and discuss trade-offs without treating a prediction as causal.
