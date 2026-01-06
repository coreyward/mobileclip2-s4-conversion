#!/usr/bin/env python3
"""
Download MobileCLIP2-S4 checkpoint from HuggingFace.
"""
import os
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

def download_mobileclip_model(output_dir: str = "../models"):
    """
    Download the MobileCLIP2-S4 checkpoint from HuggingFace.
    
    Args:
        output_dir: Directory to save the downloaded model
    """
    print("Downloading MobileCLIP2-S4 checkpoint from HuggingFace...")
    
    # Create output directory
    output_path = Path(__file__).parent / output_dir
    output_path.mkdir(parents=True, exist_ok=True)
    
    try:
        # Download the checkpoint
        checkpoint_path = hf_hub_download(
            repo_id="apple/MobileCLIP2-S4",
            filename="mobileclip2_s4.pt",
            cache_dir=str(output_path),
            local_dir=str(output_path),
            local_dir_use_symlinks=False
        )
        
        print(f"✓ Downloaded checkpoint to: {checkpoint_path}")
        return checkpoint_path
        
    except Exception as e:
        print(f"✗ Error downloading model: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    download_mobileclip_model()
