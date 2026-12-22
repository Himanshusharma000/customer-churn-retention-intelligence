from pathlib import Path
import json
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
    roc_auc_score,average_precision_score,confusion_matrix,precision_recall_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"/"raw"/"Telco-Customer-Churn.csv"
OUT=ROOT/"outputs"; MODELS=ROOT/"models"
def main():
    if not DATA.exists(): raise FileNotFoundError("Run python download_data.py first.")
    OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    df=pd.read_csv(DATA)
    expected={"customerID","Churn","tenure","MonthlyCharges","TotalCharges"}
    if not expected.issubset(df.columns): raise ValueError(f"Missing columns: {expected-set(df.columns)}")
    df["TotalCharges"]=pd.to_numeric(df.TotalCharges,errors="coerce")
    df=df.drop(columns=["customerID"])
    y=(df.pop("Churn").astype(str).str.strip()=="Yes").astype(int)
    raw_for_sql=df.copy(); raw_for_sql["Churn"]=y
    with sqlite3.connect(OUT/"telco_churn.db") as con: raw_for_sql.to_sql("customers",con,if_exists="replace",index=False)
    X=df
    numeric=X.select_dtypes(include=["number"]).columns.tolist()
    categorical=[c for c in X.columns if c not in numeric]
    def make_preprocessor():
        # Each estimator gets its own fitted preprocessing state.
        return ColumnTransformer([
          ("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric),
          ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),categorical)
        ])
    prep=ColumnTransformer([
      ("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric),
      ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),categorical)
    ])
    X_train,X_temp,y_train,y_temp=train_test_split(X,y,test_size=.4,stratify=y,random_state=42)
    X_val,X_test,y_val,y_test=train_test_split(X_temp,y_temp,test_size=.5,stratify=y_temp,random_state=42)
    models={
      "Logistic Regression":LogisticRegression(max_iter=2000,class_weight="balanced"),
      "Random Forest":RandomForestClassifier(n_estimators=350,min_samples_leaf=3,class_weight="balanced_subsample",random_state=42,n_jobs=-1),
      "Hist Gradient Boosting":HistGradientBoostingClassifier(max_iter=180,learning_rate=.08,l2_regularization=1.0,random_state=42)
    }
    fitted={}; valrows=[]
    for name,est in models.items():
        pipe=Pipeline([("prep",make_preprocessor()),("model",est)])
        pipe.fit(X_train,y_train)
        p=pipe.predict_proba(X_val)[:,1]
        prec,rec,thr=precision_recall_curve(y_val,p)
        f1=2*prec*rec/(prec+rec+1e-12)
        # Choose threshold on validation only; keep test untouched.
        ix=int(np.nanargmax(f1[:-1])) if len(thr) else 0
        threshold=float(thr[ix]) if len(thr) else .5
        valrows.append((name,roc_auc_score(y_val,p),average_precision_score(y_val,p),threshold))
        fitted[name]=(pipe,threshold)
    selected=max(valrows,key=lambda r:r[2])
    name=selected[0]; pipe,threshold=fitted[name]
    probs=pipe.predict_proba(X_test)[:,1]; pred=(probs>=threshold).astype(int)
    metrics={
      "dataset_rows":int(len(df)),"churn_prevalence":float(y.mean()),
      "selected_model":name,"threshold_selected_on_validation":threshold,
      "test":{"accuracy":float(accuracy_score(y_test,pred)),"precision":float(precision_score(y_test,pred,zero_division=0)),
      "recall":float(recall_score(y_test,pred,zero_division=0)),"f1":float(f1_score(y_test,pred,zero_division=0)),
      "roc_auc":float(roc_auc_score(y_test,probs)),"pr_auc":float(average_precision_score(y_test,probs)),
      "confusion_matrix":confusion_matrix(y_test,pred).tolist()},
      "validation_model_comparison":[{"model":r[0],"roc_auc":r[1],"pr_auc":r[2],"threshold":r[3]} for r in valrows]
    }
    (OUT/"model_metrics.json").write_text(json.dumps(metrics,indent=2))
    pd.DataFrame({"actual":y_test.to_numpy(),"score":probs}).to_csv(OUT/"test_predictions.csv",index=False)
    joblib.dump({"pipeline":pipe,"threshold":threshold,"features":list(X.columns)},MODELS/"best_model.joblib")
    # Permutation importance on held-out test; report it as predictive importance, not causality.
    imp=permutation_importance(pipe,X_test,y_test,n_repeats=8,random_state=42,scoring="average_precision",n_jobs=-1)
    pd.DataFrame({"feature":X.columns,"importance_mean":imp.importances_mean,"importance_std":imp.importances_std}).sort_values("importance_mean",ascending=False).to_csv(OUT/"permutation_importance.csv",index=False)
    # Optional model-agnostic SHAP explanations on transformed features.
    try:
        import shap
        background=pipe.named_steps["prep"].transform(X_train.sample(min(40,len(X_train)),random_state=42))
        explain=pipe.named_steps["prep"].transform(X_test.sample(min(25,len(X_test)),random_state=43))
        explainer=shap.Explainer(pipe.named_steps["model"].predict_proba,background,algorithm="permutation")
        shap_values=explainer(explain,max_evals=2*explain.shape[1]+1)
        values=shap_values.values
        if values.ndim==3: values=values[:,:,1]
        names=pipe.named_steps["prep"].get_feature_names_out()
        pd.DataFrame({"feature":names,"mean_abs_shap":np.abs(values).mean(axis=0)}).sort_values("mean_abs_shap",ascending=False).to_csv(OUT/"shap_importance.csv",index=False)
    except Exception as exc:
        (OUT/"shap_status.txt").write_text(f"SHAP explanation skipped: {type(exc).__name__}: {exc}\\nInstall compatible shap and rerun train.py.")
    print(json.dumps(metrics,indent=2))
if __name__=="__main__": main()
