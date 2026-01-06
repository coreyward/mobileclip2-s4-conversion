#!/usr/bin/env python3
"""
Main conversion pipeline for MobileCLIP2-S4 to Core ML.

This orchestrates the full conversion process:
1. Download the checkpoint from HuggingFace
2. Convert image encoder to Core ML (with dynamic shape fixes)
3. Convert text encoder to Core ML (with MHA replacement + tokenizer export)
4. Generate metadata for Swift integration

Usage:
    cd embeddings
    source venv/bin/activate
    python scripts/convert_all.py

Outputs:
    models/MobileCLIP2-S4-Image.mlpackage  - Image encoder
    models/MobileCLIP2-S4-Text.mlpackage   - Text encoder  
    models/tokenizer.json                   - BPE tokenizer data
    models/metadata.json                    - Swift integration metadata
"""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
MODELS_DIR = SCRIPT_DIR.parent / "models"


def run_script(script_name: str) -> bool:
    """Run a conversion script and return success status."""
    script_path = SCRIPT_DIR / script_name
    print(f"\n{'='*60}")
    print(f"Running: {script_name}")
    print('='*60)
    
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(SCRIPT_DIR.parent),
    )
    
    return result.returncode == 0


def generate_metadata() -> dict:
    """Generate metadata JSON for Swift integration."""
    import coremltools as ct
    
    image_model_path = MODELS_DIR / "MobileCLIP2-S4-Image.mlpackage"
    text_model_path = MODELS_DIR / "MobileCLIP2-S4-Text.mlpackage"
    tokenizer_path = MODELS_DIR / "tokenizer.json"
    
    # Load models to get specs
    image_model = ct.models.MLModel(str(image_model_path))
    text_model = ct.models.MLModel(str(text_model_path))
    
    # Get embedding dimensions from specs
    image_spec = image_model.get_spec()
    text_spec = text_model.get_spec()
    
    image_embed_dim = int(image_spec.description.output[0].type.multiArrayType.shape[1])
    text_embed_dim = int(text_spec.description.output[0].type.multiArrayType.shape[1])
    
    # Load tokenizer to get vocab info
    with open(tokenizer_path) as f:
        tokenizer_data = json.load(f)
    
    metadata = {
        "model_name": "MobileCLIP2-S4",
        "version": "1.0.0",
        "description": "MobileCLIP2-S4 optimized for Apple Neural Engine",
        "source": "https://huggingface.co/apple/MobileCLIP2-S4",
        "image_encoder": {
            "filename": "MobileCLIP2-S4-Image.mlpackage",
            "input_name": "image",
            "output_name": "embedding",
            "input_size": [256, 256],
            "channels": 3,
            "normalization": {
                "mean": [0.48145466, 0.4578275, 0.40821073],
                "std": [0.26862954, 0.26130258, 0.27577711],
                "note": "Normalization is baked into the Core ML model"
            },
            "embedding_dim": image_embed_dim
        },
        "text_encoder": {
            "filename": "MobileCLIP2-S4-Text.mlpackage",
            "input_name": "input_ids",
            "output_name": "embedding",
            "context_length": tokenizer_data["context_length"],
            "vocab_size": tokenizer_data["vocab_size"],
            "embedding_dim": text_embed_dim,
            "tokenizer_file": "tokenizer.json",
            "special_tokens": tokenizer_data["special_tokens"]
        },
        "usage": {
            "similarity": "Dot product (vectors are L2-normalized)",
            "threshold_suggestions": {
                "high_confidence": 0.3,
                "medium_confidence": 0.2,
                "low_confidence": 0.1
            },
            "note": "Tune thresholds based on your specific use case"
        }
    }
    
    output_path = MODELS_DIR / "metadata.json"
    with open(output_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"  Saved metadata to: {output_path}")
    return metadata


def main():
    print("=" * 60)
    print("MobileCLIP2-S4 to Core ML Conversion Pipeline")
    print("=" * 60)
    
    # Step 1: Download model (if not present)
    checkpoint = MODELS_DIR / "mobileclip2_s4.pt"
    if not checkpoint.exists():
        print("\n[1/4] Downloading checkpoint...")
        if not run_script("download_model.py"):
            print("ERROR: Failed to download model")
            sys.exit(1)
    else:
        print(f"\n[1/4] Checkpoint already exists: {checkpoint}")
    
    # Step 2: Convert image encoder
    print("\n[2/4] Converting image encoder...")
    if not run_script("convert_fixed.py"):
        print("ERROR: Image encoder conversion failed")
        sys.exit(1)
    
    # Step 3: Convert text encoder
    print("\n[3/4] Converting text encoder...")
    if not run_script("convert_text.py"):
        print("ERROR: Text encoder conversion failed")
        sys.exit(1)
    
    # Step 4: Generate metadata
    print("\n[4/4] Generating metadata...")
    metadata = generate_metadata()
    
    # Summary
    print("\n" + "=" * 60)
    print("CONVERSION COMPLETE")
    print("=" * 60)
    print("\nGenerated files in embeddings/models/:")
    print(f"  - MobileCLIP2-S4-Image.mlpackage ({metadata['image_encoder']['embedding_dim']}-dim embeddings)")
    print(f"  - MobileCLIP2-S4-Text.mlpackage ({metadata['text_encoder']['embedding_dim']}-dim embeddings)")
    print(f"  - tokenizer.json (vocab: {metadata['text_encoder']['vocab_size']} tokens)")
    print(f"  - metadata.json (Swift integration info)")
    print("\nSwift Integration:")
    print("  1. Add .mlpackage files to Xcode project")
    print("  2. Implement BPE tokenizer using tokenizer.json")
    print("  3. Use Vision framework for image input")
    print("  4. Compute similarity via dot product")
    print("\nThe models run on Apple Neural Engine (macOS 13.0+)")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nConversion interrupted")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
