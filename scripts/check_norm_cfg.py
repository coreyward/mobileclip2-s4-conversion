
import open_clip
import torch
from pathlib import Path

def check_config():
    model_name = "MobileCLIP2-S4"
    # We don't necessarily need the checkpoint just to check the default config for the model architecture in open_clip
    try:
        model, _, preprocess_cfg = open_clip.create_model_and_transforms(model_name)
        print(f"Model: {model_name}")
        print(f"Preprocess Config: {preprocess_cfg}")
    except Exception as e:
        print(f"Error loading model config: {e}")

if __name__ == "__main__":
    check_config()
