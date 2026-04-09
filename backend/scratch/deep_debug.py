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
    
    resp = requests.post(url, json=payload, timeout=20)
    data = resp.json()
    
    print("ROOT KEYS:", data.keys())
    if "outputs" in data:
        # data["outputs"] is a list of results, one for each image
        for i, out in enumerate(data["outputs"]):
            print(f"OUTPUT[{i}] KEYS:", out.keys())
            # Usually workflows have block IDs as keys inside the output
            # Let's find any key that looks like it has predictions
            for key, val in out.items():
                if isinstance(val, dict) and "predictions" in val:
                    print(f"FOUND PREDICTIONS IN KEY: '{key}'")
                    print("SAMPLE:", val["predictions"][0] if val["predictions"] else "Empty")
                elif isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict) and "class" in val[0]:
                    print(f"FOUND DETECTION LIST IN KEY: '{key}'")
                    print("SAMPLE:", val[0])

if __name__ == "__main__":
    debug_workflow()
