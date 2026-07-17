from ultralytics import YOLO
import os

def main():
    dataset_location = "football-players-detection-1"
    yaml_path = f"{dataset_location}/data.yaml"
    
    print(f"Using existing dataset at: {yaml_path}")

    # 1. Initialize YOLO11 (also a checkpoint)
    print("YOLO11 working...") 
    model = YOLO("yolo11s.pt") 

    # 2. Train the Model
    print("Starting training on GPU...")
    results = model.train(
        data=yaml_path,
        epochs=50,          
        imgsz=640,             # Standard broadcast resolution scaling
        batch=16,             
        device=0,          
        project="models",      
        name="player_tracker"  
    )
    
    print("Training completed !!!")

if __name__ == '__main__':
    main()