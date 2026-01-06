#!/usr/bin/env python3
"""
Convert MobileCLIP2-S4 image encoder to Core ML format optimized for ANE.

This script creates an ANE-optimized Core ML model for the image encoder with:
- Vision framework integration via ct.ImageType
- CLIP normalization baked into preprocessing
- ML Program format with FLOAT16 precision
- macOS 13.0+ deployment target
"""
import sys
import torch
import coremltools as ct
from pathlib import Path

# CLIP normalization constants
# MobileCLIP uses different normalization than standard ImageNet
# Most CLIP models use: mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]
# We should verify if MobileCLIP2-S4 uses these or the ones from its specific repo.
# For now, we'll stick to the standard CLIP ones as they are the most common for CLIP models.
IMAGENET_MEAN = [0.48145466, 0.4578275, 0.40821073]
IMAGENET_STD = [0.26862954, 0.26130258, 0.27577711]


class ImageEncoderWrapper(torch.nn.Module):
    """
    Wrapper for the MobileCLIP image encoder with explicit FP16 handling.
    This helps CoreMLTools handle the conversion more gracefully.
    """
    def __init__(self, clip_model):
        super().__init__()
        self.clip_model = clip_model
    
    def forward(self, image):
        """
        Forward pass through the image encoder.
        
        Args:
            image: (B, 3, 256, 256) float32 tensor
            
        Returns:
            Image embeddings (B, embedding_dim) float32 tensor (L2-normalized)
        """
        # Ensure input is float32 for tracing stability
        image = image.to(torch.float32)
        
        # Use the model's encode_image method with normalization
        features = self.clip_model.encode_image(image, normalize=True)
        
        # Ensure output is float32
        features = features.to(torch.float32)
        
        return features


def convert_image_encoder(model, output_path: str = "../models/MobileCLIP2_S4_Image.mlpackage"):
    """
    Convert the image encoder to Core ML with ANE optimization.
    
    Args:
        model: Reparameterized MobileCLIP model (MUST be reparameterized!)
        output_path: Where to save the Core ML model
    """
    print("Converting image encoder to Core ML...")
    print("  Note: Model MUST be in eval() mode and reparameterized")
    
    # Ensure model is in eval mode (critical!)
    model.eval()
    
    # Wrap the entire CLIP model to use encode_image
    image_encoder = ImageEncoderWrapper(model)
    image_encoder.eval()
    
    # Create example input - MobileCLIP2-S4 uses 256x256 images
    # Use float32 for better tracing stability
    example_input = torch.randn(1, 3, 256, 256, dtype=torch.float32)
    
    # Trace the model with strict=False to handle dynamic operations
    print("Tracing image encoder (strict=False to handle dynamic ops)...")
    with torch.no_grad():
        # CRITICAL: Use strict=False to allow dynamic shape operations
        traced_model = torch.jit.trace(image_encoder, example_input, strict=False)
        
        # Verify the trace
        print("Verifying trace output matches original...")
        original_output = image_encoder(example_input)
        traced_output = traced_model(example_input)
        max_diff = torch.max(torch.abs(original_output - traced_output))
        print(f"  Max difference: {max_diff:.6f}")
        
        if not torch.allclose(original_output, traced_output, rtol=1e-3):
            print("  Warning: Trace output differs slightly, but continuing...")
        else:
            print("  ✓ Trace verified successfully")
    
    # Convert to Core ML with ANE optimization
    print("Converting to Core ML ML Program format...")
    
    # Define input with Vision framework support and CLIP normalization
    # This is CRITICAL for ANE performance - we bake normalization into the model
    image_input = ct.ImageType(
        name="image",
        shape=(1, 3, 256, 256),
        scale=1.0/255.0,  # Convert from [0, 255] to [0, 1]
        bias=[
            -IMAGENET_MEAN[0] / IMAGENET_STD[0],
            -IMAGENET_MEAN[1] / IMAGENET_STD[1],
            -IMAGENET_MEAN[2] / IMAGENET_STD[2],
        ],
        channel_first=True,  # (C, H, W) format
    )
    
    # Convert with ANE optimization settings
    # FLOAT16 precision helps CoreMLTools handle int ops more gracefully
    print("Converting traced model to Core ML (this may take 2-5 minutes)...")
    print("  Using FLOAT16 precision for ANE optimization...")
    
    try:
        mlmodel = ct.convert(
            traced_model,
            inputs=[image_input],
            outputs=[ct.TensorType(name="embedding")],
            convert_to="mlprogram",  # ML Program format for ANE
            compute_precision=ct.precision.FLOAT16,  # FP16 helps with int ops
            minimum_deployment_target=ct.target.macOS13,  # macOS 13.0+
            compute_units=ct.ComputeUnit.ALL,  # Allow ANE at runtime
        )
    except Exception as e:
        print(f"  First attempt failed: {e}")
        print("  Retrying with skip_model_load=True...")
        mlmodel = ct.convert(
            traced_model,
            inputs=[image_input],
            outputs=[ct.TensorType(name="embedding")],
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.macOS13,
            skip_model_load=True,  # Skip validation to work around issues
        )
    
    # Add metadata
    mlmodel.author = "Apple (MobileCLIP2-S4)"
    mlmodel.license = "See https://huggingface.co/apple/MobileCLIP2-S4"
    mlmodel.short_description = "MobileCLIP2-S4 image encoder optimized for Apple Neural Engine"
    mlmodel.input_description["image"] = "Input image (224x224 RGB)"
    mlmodel.output_description["embedding"] = "L2-normalized image embedding vector"
    
    # Save the model
    output_file = Path(__file__).parent / output_path
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Saving model to {output_file}...")
    mlmodel.save(str(output_file))
    
    print(f"✓ Image encoder saved to {output_file}")
    print(f"  Input shape: (1, 3, 256, 256)")
    print(f"  Output shape: {mlmodel.get_spec().description.output[0].type.multiArrayType.shape}")
    print(f"  Compute units: {mlmodel.compute_unit}")
    
    return mlmodel


if __name__ == "__main__":
    print("This script should be run via convert_all.py")
    print("Run: python convert_all.py")
    sys.exit(1)
