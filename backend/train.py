import os
import sys
from ultralytics import YOLO
from roboflow import Roboflow

def train_model(api_key, workspace, project, version, epochs=10, imgsz=640):
    """
    Downloads a dataset from Roboflow and fine-tunes a YOLO model.
    """
    try:
        # 1. Initialize Roboflow and download dataset
        rf = Roboflow(api_key=api_key)
        project_obj = rf.workspace(workspace).project(project)
        dataset = project_obj.version(version).download("yolov11") # latest format
        
        print(f"[TRAIN] Dataset downloaded to: {dataset.location}")
        
        # 2. Load a base model (Nano is best for CPU)
        model = YOLO("yolo11n.pt")
        
        # 3. Start training
        print(f"[TRAIN] Starting training for {epochs} epochs on CPU...")
        results = model.train(
            data=os.path.join(dataset.location, "data.yaml"),
            epochs=epochs,
            imgsz=imgsz,
            device="cpu",  # Force CPU
            project="helmet_training",
            name="experiment_1",
            exist_ok=True
        )
        
        print("[TRAIN] Training complete!")
        return results
        
    except Exception as e:
        print(f"[TRAIN ERROR] {e}")
        return None

if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Usage: python train.py <api_key> <workspace> <project> <version> [epochs]")
        sys.exit(1)
        
    api_key = sys.argv[1]
    workspace = sys.argv[2]
    project = sys.argv[3]
    version = int(sys.argv[4])
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 10
    
    train_model(api_key, workspace, project, version, epochs)
