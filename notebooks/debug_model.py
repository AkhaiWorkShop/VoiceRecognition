
import torch
import os
import json

MODEL_PATH = "D:/akhai/python/VoiceRecognition/data/saved/model_best.pth"

if os.path.exists(MODEL_PATH):
    try:
        state_dict = torch.load(MODEL_PATH, map_location=torch.device("cpu"))
        shapes = {k: str(v.shape) for k, v in state_dict.items()}
        with open("model_shapes.json", "w") as f:
            json.dump(shapes, f, indent=2)
        print("Shapes saved to model_shapes.json")
    except Exception as e:
        print(f"Error loading state dict: {e}")
else:
    print("File does not exist.")
