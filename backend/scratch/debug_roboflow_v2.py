import requests
import base64
import os
import json
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ.get("ROBOFLOW_API_KEY")
WORKSPACE = os.environ.get("ROBOFLOW_WORKSPACE")
WORKFLOW_ID = os.environ.get("ROBOFLOW_WORKFLOW_ID")
IMAGE_PATH = r"C:\Users\ACER\OneDrive\Desktop\DIP_PROJECT\Media\riders_2.jpg"

def debug_workflow():
    with open(IMAGE_PATH, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode('utf-8')
    
    url = f"https://detect.roboflow.com/{WORKSPACE}/workflows/{WORKFLOW_ID}?api_key={API_KEY}"
    payload = {"image": {"type": "base64", "value": img_base64}}
    
    try:
        resp = requests.post(url, json=payload, timeout=20)
        data = resp.json()
        print("ROOT KEYS:", data.keys())
        
        if "outputs" in data:
            for i, out in enumerate(data["outputs"]):
                print(f"OUTPUT [{i}] KEYS:", out.keys())
                if "predictions" in out:
                    preds = out["predictions"]
                    print(f"FOUND {len(preds)} PREDICTIONS IN OUTPUT [{i}]")
                    if preds:
                        print("SAMPLE PREDICTION:", preds[0])
                        print("ALL CLASSES:", list(set([p.get('class', 'N/A') for p in preds])))
        elif "predictions" in data:
            preds = data["predictions"]
            print(f"FOUND {len(preds)} PREDICTIONS IN ROOT")
            if preds:
                print("SAMPLE PREDICTION:", preds[0])
                print("ALL CLASSES:", list(set([p.get('class', 'N/A') for p in preds])))
    except Exception as e:
        print("DEBUG ERROR:", e)

if __name__ == "__main__":
    debug_workflow()
