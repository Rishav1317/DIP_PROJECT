import os
import sys
import json
from ultralytics import YOLO

def evaluate_model(model_path, data_yaml):
    """
    Evaluates a YOLO model on a validation dataset and returns metrics.
    """
    try:
        # 1. Load the model
        if not os.path.exists(model_path):
            return {"error": f"Model not found at {model_path}"}
        
        model = YOLO(model_path)
        
        # 2. Run validation
        print(f"[EVAL] Evaluating {model_path} against {data_yaml}...")
        metrics = model.val(data=data_yaml, device="cpu")
        
        # 3. Extract key metrics
        report = {
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "fitness": round(float(metrics.fitness), 4)
        }
        
        print(f"[EVAL] Evaluation complete: {report}")
        return report
        
    except Exception as e:
        print(f"[EVAL ERROR] {e}")
        return {"error": str(e)}

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python evaluate.py <model_path> <data_yaml>")
        sys.exit(1)
        
    model_p = sys.argv[1]
    data_y = sys.argv[2]
    
    res = evaluate_model(model_p, data_y)
    print(json.dumps(res))
