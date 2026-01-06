#!/usr/bin/env python3
"""
MobileCLIP2-S4 to Core ML Conversion with Dynamic Shape Fix

This script converts MobileCLIP2-S4's image encoder to Core ML by patching
the dynamic shape operations that break torch.jit.trace/coremltools.

The Problem:
    FastViT's Attention class uses `B, C, H, W = x.shape` which creates
    dynamic tensor operations that coremltools cannot handle during
    MIL conversion.

The Fix:
    Monkeypatch Attention.forward() to use hardcoded spatial dimensions
    based on the known feature map sizes at each stage:
    - Stage 3: 8x8 (after stem 64x64 -> stage0 64x64 -> stage1 32x32 -> stage2 16x16 -> stage3 8x8)
    - Stage 4: 4x4 (after stage4 downsample)

Usage:
    cd embeddings
    source venv/bin/activate
    python scripts/convert_fixed.py

Output:
    models/MobileCLIP2-S4-Image.mlpackage
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure we can import from the scripts directory
SCRIPT_DIR = Path(__file__).parent
MODELS_DIR = SCRIPT_DIR.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Model configuration for MobileCLIP2-S4
INPUT_SIZE = 256  # MobileCLIP2-S4 uses 256x256 input
EMBEDDING_DIM = 768  # Output embedding dimension

# Feature map sizes at attention stages (after downsampling)
# Stage 3: 256 -> stem(64) -> s0(64) -> s1(32) -> s2(16) -> s3_down(8) = 8x8
# Stage 4: 8 -> s4_down(4) = 4x4
ATTENTION_STAGE_SIZES = {
    3: (8, 8),
    4: (4, 4),
}

# CLIP normalization constants (baked into preprocessing)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def create_fixed_attention_forward(height: int, width: int):
    """
    Create a fixed forward function for Attention class with hardcoded H, W.

    This replaces the dynamic `B, C, H, W = x.shape` with static values,
    allowing torch.jit.trace and coremltools to properly trace the graph.

    Args:
        height: Fixed height of feature map
        width: Fixed width of feature map

    Returns:
        A forward function with hardcoded spatial dimensions
    """

    def fixed_forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original: B, C, H, W = x.shape
        # Fixed: Use hardcoded H, W
        B = x.shape[0]
        C = x.shape[1]
        H = height  # Hardcoded
        W = width  # Hardcoded
        N = H * W

        x = x.flatten(2).transpose(-2, -1)  # (B, N, C)
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)

        # Use scaled_dot_product_attention for efficiency
        # Note: During tracing, fused_attn might be True, but we use explicit
        # attention for better Core ML compatibility
        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        # Reshape back to spatial format with hardcoded dimensions
        x = x.transpose(-2, -1).reshape(B, C, H, W)

        return x

    return fixed_forward


def patch_attention_modules(model: nn.Module) -> None:
    """
    Patch all Attention modules in the model with fixed forward functions.

    This function traverses the model and replaces the forward method of
    any Attention module found in stages 3 and 4 with a version that uses
    hardcoded spatial dimensions.

    Args:
        model: The model to patch (modified in-place)
    """
    from timm.models.fastvit import Attention

    trunk = model.visual.trunk

    for stage_idx, (h, w) in ATTENTION_STAGE_SIZES.items():
        if stage_idx >= len(trunk.stages):
            continue

        stage = trunk.stages[stage_idx]
        for block in stage.blocks:
            if hasattr(block, "token_mixer") and isinstance(block.token_mixer, Attention):
                # Create and bind the fixed forward function
                fixed_fn = create_fixed_attention_forward(h, w)
                # Bind as a method
                block.token_mixer.forward = fixed_fn.__get__(
                    block.token_mixer, type(block.token_mixer)
                )
                print(f"  Patched Attention in stage {stage_idx} with H={h}, W={w}")


def reparameterize_model(model: nn.Module) -> nn.Module:
    """
    Reparameterize MobileOne blocks for efficient inference.

    MobileOne uses multi-branch architecture during training that can be
    fused into single convolutions for inference. This is critical for
    ANE efficiency.

    Args:
        model: Model to reparameterize

    Returns:
        Reparameterized model
    """
    from mobileclip.modules.common.mobileone import reparameterize_model as reparam_fn

    model = reparam_fn(model)
    return model


class ImageEncoderWrapper(nn.Module):
    """
    Wrapper for the image encoder that:
    1. Handles the CLIP visual encoder interface
    2. Applies L2 normalization to output embeddings

    This produces embeddings ready for similarity computation.
    """

    def __init__(self, visual_encoder: nn.Module):
        super().__init__()
        self.visual = visual_encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get features from visual encoder
        features = self.visual(x)

        # L2 normalize for cosine similarity
        features = F.normalize(features, p=2, dim=-1)

        return features


def convert_to_coreml(
    traced_model: torch.jit.ScriptModule,
    output_path: Path,
) -> None:
    """
    Convert traced PyTorch model to Core ML format.

    Args:
        traced_model: JIT traced model
        output_path: Path for output .mlpackage
    """
    import coremltools as ct

    print("\nConverting to Core ML...")

    # Define input with CLIP preprocessing baked in
    # This means the Core ML model accepts raw images and handles normalization
    image_input = ct.ImageType(
        name="image",
        shape=(1, 3, INPUT_SIZE, INPUT_SIZE),
        scale=1.0 / 255.0,  # Convert 0-255 to 0-1
        bias=[
            -CLIP_MEAN[0] / CLIP_STD[0],
            -CLIP_MEAN[1] / CLIP_STD[1],
            -CLIP_MEAN[2] / CLIP_STD[2],
        ],
        color_layout=ct.colorlayout.RGB,
    )

    # Convert to ML Program format for ANE optimization
    mlmodel = ct.convert(
        traced_model,
        inputs=[image_input],
        outputs=[ct.TensorType(name="embedding", dtype=float)],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS13,
        convert_to="mlprogram",
    )

    # Add metadata
    mlmodel.author = "MobileCLIP2-S4 Conversion"
    mlmodel.short_description = (
        "MobileCLIP2-S4 image encoder for semantic similarity. "
        "Outputs L2-normalized 768-dim embeddings."
    )
    mlmodel.version = "1.0"

    # Add input/output descriptions
    spec = mlmodel.get_spec()
    spec.description.input[0].shortDescription = (
        f"RGB image, {INPUT_SIZE}x{INPUT_SIZE} pixels"
    )
    spec.description.output[0].shortDescription = (
        f"L2-normalized embedding vector ({EMBEDDING_DIM} dimensions)"
    )

    # Save
    mlmodel.save(str(output_path))
    print(f"Saved Core ML model to: {output_path}")


def main():
    """Main conversion pipeline."""
    import open_clip

    checkpoint_path = MODELS_DIR / "mobileclip2_s4.pt"
    output_path = MODELS_DIR / "MobileCLIP2-S4-Image.mlpackage"

    # Check for checkpoint
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Run: python scripts/download_model.py")
        sys.exit(1)

    print("=" * 60)
    print("MobileCLIP2-S4 Image Encoder -> Core ML Conversion")
    print("=" * 60)

    # Step 1: Load model
    print("\n[1/5] Loading MobileCLIP2-S4...")
    model, _, preprocess_cfg = open_clip.create_model_and_transforms(
        "MobileCLIP2-S4",
        pretrained=str(checkpoint_path),
    )
    model.eval()
    print(f"  Loaded from: {checkpoint_path}")
    print(f"  Input size: {INPUT_SIZE}x{INPUT_SIZE}")

    # Step 2: Apply monkeypatch for dynamic shapes
    print("\n[2/5] Patching Attention modules for static shapes...")
    patch_attention_modules(model)

    # Step 3: Reparameterize for inference
    print("\n[3/5] Reparameterizing model for inference...")
    model = reparameterize_model(model)
    print("  MobileOne blocks fused")

    # Step 4: Wrap and trace
    print("\n[4/5] Creating wrapper and tracing...")
    wrapped_model = ImageEncoderWrapper(model.visual)
    wrapped_model.eval()

    # Create dummy input for tracing
    dummy_input = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)

    # Verify forward pass works
    print("  Verifying forward pass...")
    with torch.no_grad():
        output = wrapped_model(dummy_input)
        print(f"  Output shape: {output.shape}")
        print(f"  Output norm: {output.norm(dim=-1).item():.4f} (should be ~1.0)")

    # Trace the model
    print("  Tracing with torch.jit.trace...")
    try:
        with torch.no_grad():
            traced_model = torch.jit.trace(wrapped_model, dummy_input, strict=False)
        print("  Tracing successful!")
    except Exception as e:
        print(f"  Tracing failed: {e}")
        print("\nConversion failed.")
        sys.exit(1)

    # Step 5: Convert to Core ML
    print("\n[5/5] Converting to Core ML...")
    try:
        convert_to_coreml(traced_model, output_path)
        print("\n" + "=" * 60)
        print("SUCCESS")
        print("=" * 60)
        print(f"\nOutput: {output_path}")
        print(f"\nTo use in Swift/Obj-C:")
        print(f"  let model = try! MobileCLIP2_S4_Image()")
        print(f"  let embedding = try! model.prediction(image: yourCGImage)")
    except Exception as e:
        print(f"Core ML conversion failed: {e}")
        print("\nConversion failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
