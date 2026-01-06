#!/usr/bin/env python3
"""
Reparameterization utilities for MobileCLIP2-S4.

This module handles the critical reparameterization step that fuses the 
MobileOne branches for efficient inference on the Apple Neural Engine.
"""
import sys
import torch
from pathlib import Path

def load_and_reparameterize_model(checkpoint_path: str):
    """
    Load the MobileCLIP2-S4 checkpoint and reparameterize it for inference.
    
    This is the CRITICAL step that transforms the training-time model into
    an inference-optimized model suitable for the Apple Neural Engine.
    
    Args:
        checkpoint_path: Path to the mobileclip2_s4.pt checkpoint
        
    Returns:
        Tuple of (reparameterized_model, tokenizer, preprocess_cfg)
    """
    import open_clip
    from mobileclip.modules.common.mobileone import reparameterize_model
    
    print(f"Loading checkpoint from {checkpoint_path}...")
    
    # Load the model using open_clip's factory function
    # This is the correct API for MobileCLIP2-S4
    model, _, preprocess_cfg = open_clip.create_model_and_transforms(
        'MobileCLIP2-S4',
        pretrained=checkpoint_path,
    )
    
    # Get the tokenizer
    tokenizer = open_clip.get_tokenizer('MobileCLIP2-S4')
    
    print("Model loaded. Starting reparameterization...")
    
    # CRITICAL: Reparameterize the model to fuse branches
    # This transforms the multi-branch MobileOne blocks into single-branch
    # inference-optimized blocks that run efficiently on the ANE
    model.eval()  # Must be in eval mode before reparameterization
    reparameterized_model = reparameterize_model(model)
    
    print("✓ Reparameterization complete")
    
    return reparameterized_model, tokenizer, preprocess_cfg

def verify_reparameterization(original_model, reparam_model, test_input):
    """
    Verify that reparameterization didn't break the model by comparing outputs.
    
    Args:
        original_model: Original model
        reparam_model: Reparameterized model
        test_input: Test input tensor
        
    Returns:
        bool: True if outputs match within tolerance
    """
    with torch.no_grad():
        original_output = original_model(test_input)
        reparam_output = reparam_model(test_input)
        
        # Check if outputs are close (within numerical precision)
        matches = torch.allclose(original_output, reparam_output, rtol=1e-3, atol=1e-5)
        
        if matches:
            print("✓ Reparameterization verification passed")
        else:
            max_diff = torch.max(torch.abs(original_output - reparam_output))
            print(f"⚠ Warning: Max difference between models: {max_diff:.6f}")
        
        return matches

if __name__ == "__main__":
    # Test the reparameterization
    checkpoint_path = Path(__file__).parent / "../models/mobileclip2_s4.pt"
    
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Run download_model.py first")
        sys.exit(1)
    
    model, tokenizer, cfg = load_and_reparameterize_model(str(checkpoint_path))
    print(f"Model config: {cfg}")
    print(f"Model type: {type(model)}")
    print(f"Has visual encoder: {hasattr(model, 'visual')}")
    print(f"Has text encoder: {hasattr(model, 'text') or hasattr(model, 'encode_text')}")
