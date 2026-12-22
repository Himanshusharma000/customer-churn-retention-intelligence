import html
from pathlib import Path
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
NAVY="#14263d"; TEAL="#087f8c"; BLUE="#4266e5"; PALETTE=[TEAL,BLUE,"#f59e0b","#8b5cf6","#e76d82"]
def design(title):
    st.set_page_config(page_title=title, page_icon="📊",layout="wide")
    st.markdown("""<style>
    .stApp{background:#f5f7fb} [data-testid="stMainBlockContainer"]{max-width:1500px;padding:2rem 2.5rem}
    [data-testid="stSidebar"]{background:#fff;border-right:1px solid #dce5f0} [data-testid="stHeader"]{background:#f5f7fb}
    h1,h2,h3{letter-spacing:-.04em;color:#14263d} [data-testid="stMetric"]{background:white;border:1px solid #e0e7f0;border-radius:18px;padding:20px;min-height:110px}
    [data-testid="stMetricValue"]{font-weight:750;color:#14263d;font-size:clamp(1.4rem,2vw,2.1rem)}
    [data-testid="stPlotlyChart"]{background:white;border:1px solid #e0e7f0;border-radius:18px;padding:8px}
    .hero{background:linear-gradient(115deg,#14263d,#1c4768 70%,#087f8c);color:white;border-radius:23px;padding:32px 36px;margin:0 0 24px}
    .hero h1{color:#fff;margin:0 0 8px;font-size:clamp(1.8rem,3vw,2.8rem)} .hero p{color:#d5ebf4;margin:0;line-height:1.6}
    .eyebrow{color:#b7e9e7;font-size:.77rem;letter-spacing:.13em;text-transform:uppercase;font-weight:700;margin-bottom:10px}
    @media(max-width:800px){[data-testid="stMainBlockContainer"]{padding:1rem}.hero{padding:20px}}
    </style>""",unsafe_allow_html=True)
def hero(name,section,subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{html.escape(section)}</div><h1>{html.escape(name)}</h1><p>{html.escape(subtitle)}</p></div>',unsafe_allow_html=True)
def plot(fig,height=385):
    fig.update_layout(height=height,paper_bgcolor="white",plot_bgcolor="white",font=dict(color=NAVY,family="Arial",size=13),colorway=PALETTE,margin=dict(l=28,r=25,t=45,b=30),legend=dict(orientation="h",y=-.17))
    fig.update_xaxes(showgrid=False);fig.update_yaxes(gridcolor="#e8eef5",zeroline=False)
    st.plotly_chart(fig,theme=None,width="stretch",config={"displaylogo":False})
def table(df):
    st.dataframe(df,hide_index=True,width="stretch")
def csv(df,name):
    st.download_button("Download "+name,df.to_csv(index=False).encode("utf-8"),name,"text/csv")
def json_download(data,name):
    st.download_button("Download "+name,json.dumps(data,indent=2),name,"application/json")
def load_json(path):
    return json.loads(path.read_text()) if path.exists() else {}
import joblib
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
NAME="Customer Churn & Retention Intelligence"
design("RetentionIQ | Customer Intelligence")
st.sidebar.title("RetentionIQ")
page=st.sidebar.radio("Workspace",["Executive overview","Customer insights","Model evaluation","Risk simulator","Batch scoring","Explainability","Learning & downloads"])
st.sidebar.caption("IBM fictional telecom sample · historical demonstration")
hero(NAME,page,"Customer behaviour, model evaluation and human-reviewed retention decisions")
MODEL=ROOT/"models"/"best_model.joblib"
SOURCE=ROOT/"data"/"raw"/"Telco-Customer-Churn.csv"
metrics=load_json(OUT/"model_metrics.json")
if not metrics:
    metrics=load_json(ROOT/"docs"/"model_metrics.json")
    if metrics: st.info("Showing published evaluation results. Train locally to enable live scoring.")
@st.cache_data
def load_data(path,modified):
    d=pd.read_csv(path); d["TotalCharges"]=pd.to_numeric(d.TotalCharges,errors="coerce")
    return d
@st.cache_resource
def load_model(path,modified):
    return joblib.load(path)
d=load_data(str(SOURCE),SOURCE.stat().st_mtime) if SOURCE.exists() else None
bundle=load_model(str(MODEL),MODEL.stat().st_mtime) if MODEL.exists() else None
test=metrics.get("test",{})
threshold=float(metrics.get("threshold_selected_on_validation",.5))
def ratio(x): return f"{float(x):.1%}"
def require_model():
    if bundle is None:
        st.warning("Run python download_data.py && python train.py to enable model scoring.")
        st.stop()
    return bundle["pipeline"],bundle["features"],float(bundle["threshold"])
if page=="Executive overview":
    if not metrics: st.warning("Train the model to generate evaluation results."); st.stop()
    a,b,c,dcol=st.columns(4)
    a.metric("Sample records",f'{metrics["dataset_rows"]:,}'); b.metric("Observed churn",ratio(metrics["churn_prevalence"])); c.metric("Test ROC-AUC",f'{test["roc_auc"]:.3f}'); dcol.metric("Test recall",ratio(test["recall"]))
    st.subheader("Model performance")
    a,b=st.columns(2)
    with a:
        m=pd.DataFrame({"Metric":["Accuracy","Precision","Recall","F1","ROC-AUC","Average precision"],"Value":[test["accuracy"],test["precision"],test["recall"],test["f1"],test["roc_auc"],test["pr_auc"]]})
        plot(px.bar(m,x="Metric",y="Value",title="Held-out test scores",color_discrete_sequence=[TEAL]).update_yaxes(range=[0,1]))
    with b:
        cmat=test["confusion_matrix"]
        plot(px.imshow(cmat,x=["Predicted stay","Predicted churn"],y=["Actual stay","Actual churn"],text_auto=True,color_continuous_scale=["#eef7f8",TEAL],title="Confusion matrix"))
    st.subheader("Business interpretation")
    st.write(f'Selected model: **{metrics["selected_model"]}**. The validation threshold of {threshold:.3f} balances sample precision and recall using validation F1. Flagged customers warrant review, not automatic decisions.')
    st.info("A high ROC-AUC shows ranking ability on this sample. It does not establish future performance or the causal impact of outreach.")
elif page=="Customer insights":
    if d is None: st.warning("Download the public IBM sample first."); st.stop()
    segment=st.selectbox("Segment by",["Contract","InternetService","PaymentMethod","TechSupport","tenure"])
    sample=d.assign(Churned=d.Churn.eq("Yes"))
    if segment=="tenure": sample["Tenure group"]=pd.cut(sample.tenure,[-1,12,24,48,72],labels=["0–12","13–24","25–48","49–72"]); segment="Tenure group"
    g=sample.groupby(segment,observed=True).agg(Customers=("Churned","size"),Churn_rate=("Churned","mean"),Churned=("Churned","sum")).reset_index()
    a,b=st.columns(2)
    with a: plot(px.bar(g,x=segment,y="Churn_rate",title="Observed churn rate by group",color_discrete_sequence=[TEAL]).update_yaxes(tickformat=".0%"))
    with b: plot(px.bar(g,x=segment,y="Customers",title="Group sample size",color_discrete_sequence=[BLUE]))
    table(g);csv(g,"customer_segments.csv")
    plot(px.box(d,x="Churn",y="MonthlyCharges",color="Churn",title="Monthly charges by historical outcome",color_discrete_sequence=PALETTE))
    st.caption("Associations are descriptive; smaller groups are less reliable and do not establish causality.")
elif page=="Model evaluation":
    if not metrics: st.warning("No evaluation artifact yet.");st.stop()
    v=pd.DataFrame(metrics["validation_model_comparison"])
    plot(px.bar(v,x="model",y=["roc_auc","pr_auc"],barmode="group",title="Validation model comparison").update_yaxes(range=[0,1]))
    table(v);csv(v,"validation_comparison.csv")
    st.write("Training / validation / test split: 60% / 20% / 20%, stratified. Model selection uses validation average precision; threshold selection uses validation F1.")
    st.subheader("Held-out test results")
    table(pd.DataFrame([dict(Metric=k,Value=val) for k,val in test.items() if k!="confusion_matrix"]))
    predpath=OUT/"test_predictions.csv"
    if predpath.exists():
        pred=pd.read_csv(predpath)
        cut=st.slider("Explore alternative thresholds (diagnostic only)",0.0,1.0,threshold,.01)
        y=pred.actual; p=pred.score.ge(cut)
        a,b,c=st.columns(3);a.metric("Precision",ratio(precision_score(y,p,zero_division=0)));b.metric("Recall",ratio(recall_score(y,p,zero_division=0)));c.metric("F1",f"{f1_score(y,p,zero_division=0):.3f}")
        plot(px.imshow(confusion_matrix(y,p,labels=[0,1]),x=["Predicted stay","Predicted churn"],y=["Actual stay","Actual churn"],text_auto=True,color_continuous_scale=["#eef7f8",TEAL],title="Threshold sensitivity"))
        st.caption("Do not select a production threshold using these test outcomes.")
    json_download(metrics,"model_metrics.json")
elif page=="Risk simulator":
    pipe,features,cut=require_model()
    st.subheader("Create a sample customer profile")
    if d is None: st.warning("Download the sample to populate profile categories.");st.stop()
    default=d.iloc[0]
    cols=st.columns(3); values={}
    for i,key in enumerate(features):
        with cols[i%3]:
            if key=="tenure": values[key]=st.number_input("Tenure (months)",0,72,int(default[key]))
            elif key in ("MonthlyCharges","TotalCharges"):
                values[key]=st.number_input(key,0.0,20000.0,float(default[key]) if pd.notna(default[key]) else 0.0)
            else:
                options=sorted(d[key].dropna().unique().tolist(),key=str); values[key]=st.selectbox(key,options,index=options.index(default[key]) if default[key] in options else 0)
    if values.get("PhoneService")=="No": values["MultipleLines"]="No phone service"
    elif values.get("MultipleLines")=="No phone service":values["MultipleLines"]="No"
    if values.get("InternetService")=="No":
        for k in ("OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"):
            if k in values:values[k]="No internet service"
    else:
        for k in ("OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"):
            if values.get(k)=="No internet service":values[k]="No"
    if st.button("Estimate churn risk",type="primary"):
        frame=pd.DataFrame([values],columns=features)
        score=float(pipe.predict_proba(frame)[0,1])
        a,b=st.columns(2);a.metric("Model churn score",ratio(score));b.metric("Validation threshold",ratio(cut))
        st.progress(score)
        st.warning("Above threshold: review for retention outreach." if score>=cut else "Below threshold: monitor; risk is not zero.")
        st.caption("Service-dependent fields are normalized to a coherent profile. Class-weighted scores are not necessarily calibrated probabilities.")
        csv(frame.assign(model_churn_score=score,above_threshold=score>=cut),"sample_risk_score.csv")
elif page=="Batch scoring":
    pipe,features,cut=require_model()
    st.write("Upload a CSV with the exact model feature columns. Use fictional examples only; data is processed in the app session.")
    if d is not None: csv(d[features].head(5),"batch_template.csv")
    uploaded=st.file_uploader("CSV file",type=["csv"])
    if uploaded:
        try:
            frame=pd.read_csv(uploaded)
            if len(frame)>10000 or len(frame)==0: raise ValueError("Provide 1–10,000 rows.")
            missing=set(features)-set(frame.columns)
            if missing: raise ValueError("Missing columns: "+", ".join(sorted(missing)))
            frame=frame[features].copy()
            for c in ("tenure","MonthlyCharges","TotalCharges","SeniorCitizen"):
                if c in frame: frame[c]=pd.to_numeric(frame[c],errors="raise")
            score=pipe.predict_proba(frame)[:,1]
            result=frame.assign(model_churn_score=score,above_threshold=score>=cut)
            st.metric("Profiles above threshold",f"{int((score>=cut).sum()):,}")
            table(result.head(100));csv(result,"batch_churn_scores.csv")
        except Exception as e:st.error("Could not score CSV: "+str(e))
elif page=="Explainability":
    imp=OUT/"permutation_importance.csv"
    if imp.exists():
        f=pd.read_csv(imp).sort_values("importance_mean");plot(px.bar(f,x="importance_mean",y="feature",orientation="h",error_x="importance_std",title="Permutation importance on held-out data",color_discrete_sequence=[TEAL]),650);table(f);csv(f,"feature_importance.csv")
    else: st.info("Train locally to generate permutation importance.")
    st.write("Permutation importance measures the decrease in predictive performance after shuffling a feature. It does not measure causality or individual customer explanations.")
else:
    st.subheader("Understand the workflow")
    st.markdown("**1. Data cleaning:** handle missing TotalCharges and remove customer IDs.\n\n**2. Model fitting:** imputation, encoding and scaling inside independent scikit-learn pipelines.\n\n**3. Validation:** compare Logistic Regression, Random Forest and HistGradientBoosting with average precision.\n\n**4. Test:** report untouched holdout performance.\n\n**5. Deployment:** score fictional profiles and export results.")
    st.write("Best fit: Data Scientist, Customer Analytics Analyst, Predictive Analytics Analyst and junior ML Analyst.")
    if metrics:json_download(metrics,"published_model_metrics.json")
    st.markdown("[Source dataset](https://github.com/IBM/telco-customer-churn-on-icp4d) · [Repository](https://github.com/Himanshusharma000/customer-churn-retention-intelligence)")
st.caption("Research and education only · fictional IBM sample · no production or causal claims.")
