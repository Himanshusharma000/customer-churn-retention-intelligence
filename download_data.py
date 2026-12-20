from pathlib import Path
from urllib.request import urlretrieve
ROOT=Path(__file__).resolve().parent
DEST=ROOT/"data"/"raw"/"Telco-Customer-Churn.csv"
URL="https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
def main():
    DEST.parent.mkdir(parents=True,exist_ok=True)
    if not DEST.exists():
        print("Downloading IBM Telco Customer Churn sample...")
        urlretrieve(URL,DEST)
    print(f"Dataset ready: {DEST} ({DEST.stat().st_size:,} bytes)")
if __name__=="__main__": main()
