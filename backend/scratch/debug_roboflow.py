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
    print(f"DEBUG: Calling Roboflow Workflow '{WORKFLOW_ID}'...")
    
    with open(IMAGE_PATH, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode('utf-8')
    
    url = f"https://detect.roboflow.com/{WORKSPACE}/workflows/{WORKFLOW_ID}?api_key={API_KEY}"
    payload = {
        "image": {
            "type": "base64",
            "value": img_base64
        }
    }
    
    resp = requests.post(url, json=payload)
    print(f"Status: {resp.status_code}")
    print("Response JSON:")
    print(json.dumps(resp.json(), indent=2))

if __name__ == "__main__":
    debug_workflow()
