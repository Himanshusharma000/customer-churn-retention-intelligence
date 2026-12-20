-- Run: sqlite3 outputs/telco_churn.db < sql/analysis.sql
-- 1. Overall churn rate
SELECT COUNT(*) AS customers,
       SUM(Churn) AS churned,
       ROUND(100.0*AVG(Churn),2) AS churn_rate_pct
FROM customers;

-- 2. Churn by contract
SELECT Contract, COUNT(*) AS customers,
       ROUND(100.0*AVG(Churn),2) AS churn_rate_pct
FROM customers GROUP BY Contract ORDER BY churn_rate_pct DESC;

-- 3. Churn by internet service
SELECT InternetService, COUNT(*) AS customers,
       ROUND(100.0*AVG(Churn),2) AS churn_rate_pct
FROM customers GROUP BY InternetService ORDER BY churn_rate_pct DESC;

-- 4. Monthly charges by churn status
SELECT Churn, COUNT(*) AS customers,
       ROUND(AVG(MonthlyCharges),2) AS avg_monthly_charges
FROM customers GROUP BY Churn;
