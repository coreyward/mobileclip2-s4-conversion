#!/usr/bin/env python3
"""
MobileCLIP2-S4 Text Encoder to Core ML Conversion

Converts the text tower of MobileCLIP2-S4 to Core ML and exports the
tokenizer for use in Swift.

Outputs:
    - models/MobileCLIP2-S4-Text.mlpackage  (Core ML model)
    - models/tokenizer.json                  (BPE tokenizer data)

Usage:
    cd embeddings
    source venv/bin/activate
    python scripts/convert_text.py
"""

import json
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Paths
SCRIPT_DIR = Path(__file__).parent
MODELS_DIR = SCRIPT_DIR.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Model configuration - hardcoded for static tracing
CONTEXT_LENGTH = 77
EMBEDDING_DIM = 768
NUM_HEADS = 12
EOT_TOKEN_ID = 49407
SOT_TOKEN_ID = 49406


class ManualMultiheadAttention(nn.Module):
    """
    Manual MHA implementation using basic ops that coremltools can convert.
    Replaces nn.MultiheadAttention which uses unsupported _native_multi_head_attention.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        batch_first: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.batch_first = batch_first
        self.scale = self.head_dim ** -0.5

        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim)) if bias else None
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.dropout = dropout

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ):
        if self.batch_first:
            batch_size, seq_len, _ = query.shape
        else:
            seq_len, batch_size, _ = query.shape
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if attn_mask is not None:
            if attn_mask.dim() == 2:
                attn_weights = attn_weights + attn_mask.unsqueeze(0).unsqueeze(0)
            else:
                attn_weights = attn_weights + attn_mask.unsqueeze(1)

        attn_weights = F.softmax(attn_weights, dim=-1)

        if self.training and self.dropout > 0:
            attn_weights = F.dropout(attn_weights, p=self.dropout)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.embed_dim)
        attn_output = self.out_proj(attn_output)

        if not self.batch_first:
            attn_output = attn_output.transpose(0, 1)

        return attn_output, None


def replace_mha_modules(model: nn.Module) -> int:
    """Replace all nn.MultiheadAttention with ManualMultiheadAttention."""
    count = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.MultiheadAttention):
            parts = name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            attr_name = parts[-1]

            manual_mha = ManualMultiheadAttention(
                embed_dim=module.embed_dim,
                num_heads=module.num_heads,
                dropout=module.dropout,
                bias=module.in_proj_bias is not None,
                batch_first=module.batch_first,
            )

            manual_mha.in_proj_weight.data = module.in_proj_weight.data.clone()
            if module.in_proj_bias is not None:
                manual_mha.in_proj_bias.data = module.in_proj_bias.data.clone()
            manual_mha.out_proj.weight.data = module.out_proj.weight.data.clone()
            manual_mha.out_proj.bias.data = module.out_proj.bias.data.clone()

            setattr(parent, attr_name, manual_mha)
            count += 1
    return count


class TextEncoder(nn.Module):
    """
    Text encoder wrapper with static shapes for Core ML conversion.
    
    Key fixes for tracing:
    1. Hardcoded sequence length (77)
    2. EOT extraction using mask multiplication instead of dynamic indexing
    3. Manual attention implementation
    """

    def __init__(self, text_model: nn.Module, text_projection: torch.Tensor):
        super().__init__()
        self.token_embedding = text_model.token_embedding
        self.positional_embedding = text_model.positional_embedding
        self.transformer = text_model.transformer
        self.ln_final = text_model.ln_final
        self.register_buffer("text_projection", text_projection)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: Token IDs, shape (1, 77), dtype int32
            
        Returns:
            L2-normalized embedding, shape (1, 768)
        """
        # Token + positional embedding
        x = self.token_embedding(input_ids)  # (1, 77, 768)
        x = x + self.positional_embedding    # (1, 77, 768)

        # Transformer blocks (no causal mask for MobileCLIP2)
        for resblock in self.transformer.resblocks:
            residual = x
            x_norm = resblock.ln_1(x)
            attn_out, _ = resblock.attn(x_norm, x_norm, x_norm, need_weights=False)
            x = residual + resblock.ls_1(attn_out)
            x = x + resblock.ls_2(resblock.mlp(resblock.ln_2(x)))

        x = self.ln_final(x)  # (1, 77, 768)

        # Extract EOT token features using mask (avoids dynamic indexing)
        # EOT token ID is 49407, create a one-hot mask
        eot_mask = (input_ids == EOT_TOKEN_ID).to(x.dtype)  # (1, 77)
        eot_mask = eot_mask.unsqueeze(-1)  # (1, 77, 1)
        
        # Masked extraction: sum over seq dim (only EOT position is non-zero)
        x = (x * eot_mask).sum(dim=1)  # (1, 768)

        # Project to embedding space
        x = x @ self.text_projection  # (1, 768)

        # L2 normalize
        x = F.normalize(x, p=2, dim=-1)

        return x


def export_tokenizer(tokenizer, output_path: Path) -> None:
    """Export tokenizer data to JSON for Swift implementation."""
    print("\nExporting tokenizer...")
    
    # Convert BPE ranks to list of merge pairs (ordered by rank)
    merges = [""] * len(tokenizer.bpe_ranks)
    for (a, b), rank in tokenizer.bpe_ranks.items():
        merges[rank] = f"{a} {b}"
    
    tokenizer_data = {
        "vocab": tokenizer.encoder,  # token -> id mapping
        "merges": merges,            # BPE merge rules in order
        "byte_encoder": {str(k): v for k, v in tokenizer.byte_encoder.items()},
        "byte_decoder": {k: v for k, v in tokenizer.byte_decoder.items()},
        "special_tokens": {
            "sot": tokenizer.sot_token_id,  # Start of text
            "eot": tokenizer.eot_token_id,  # End of text
        },
        "context_length": tokenizer.context_length,
        "vocab_size": tokenizer.vocab_size,
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tokenizer_data, f, ensure_ascii=False, indent=2)
    
    print(f"  Saved tokenizer to: {output_path}")
    print(f"  Vocab size: {tokenizer.vocab_size}")
    print(f"  Merge rules: {len(merges)}")


def convert_to_coreml(traced_model, output_path: Path) -> None:
    """Convert traced model to Core ML."""
    import coremltools as ct

    print("\nConverting to Core ML...")

    mlmodel = ct.convert(
        traced_model,
        inputs=[
            ct.TensorType(
                name="input_ids",
                shape=(1, CONTEXT_LENGTH),
                dtype=int,
            )
        ],
        outputs=[ct.TensorType(name="embedding", dtype=float)],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS13,
        convert_to="mlprogram",
    )

    mlmodel.author = "MobileCLIP2-S4 Conversion"
    mlmodel.short_description = (
        f"MobileCLIP2-S4 text encoder. Input: token IDs (1, {CONTEXT_LENGTH}). "
        f"Output: L2-normalized {EMBEDDING_DIM}-dim embedding."
    )
    mlmodel.version = "1.0"

    mlmodel.save(str(output_path))
    print(f"  Saved model to: {output_path}")


def main():
    import open_clip

    checkpoint_path = MODELS_DIR / "mobileclip2_s4.pt"
    model_output = MODELS_DIR / "MobileCLIP2-S4-Text.mlpackage"
    tokenizer_output = MODELS_DIR / "tokenizer.json"

    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Run: python scripts/download_model.py")
        sys.exit(1)

    print("=" * 60)
    print("MobileCLIP2-S4 Text Encoder -> Core ML")
    print("=" * 60)

    # Load model
    print("\n[1/6] Loading model...")
    model, _, _ = open_clip.create_model_and_transforms(
        "MobileCLIP2-S4",
        pretrained=str(checkpoint_path),
    )
    model.eval()
    print(f"  Loaded from: {checkpoint_path}")

    # Export tokenizer
    print("\n[2/6] Exporting tokenizer...")
    tokenizer = open_clip.get_tokenizer("MobileCLIP2-S4")
    export_tokenizer(tokenizer, tokenizer_output)

    # Replace MHA modules
    print("\n[3/6] Replacing MultiheadAttention modules...")
    count = replace_mha_modules(model.text)
    print(f"  Replaced {count} modules")

    # Create wrapper
    print("\n[4/6] Creating text encoder wrapper...")
    text_encoder = TextEncoder(
        model.text,
        model.text.text_projection.clone(),
    )
    text_encoder.eval()

    # Verify output matches original
    print("\n[5/6] Verifying output...")
    test_tokens = tokenizer(["a photo of a cat"])
    print(f"  Test input shape: {test_tokens.shape}")

    with torch.no_grad():
        # Our wrapper output
        our_output = text_encoder(test_tokens)
        print(f"  Our output shape: {our_output.shape}")
        print(f"  Our output norm: {our_output.norm(dim=-1).item():.4f}")

        # Original model output
        orig_output = model.encode_text(test_tokens)
        orig_output = F.normalize(orig_output, p=2, dim=-1)
        
        similarity = F.cosine_similarity(our_output, orig_output, dim=-1).item()
        print(f"  Similarity to original: {similarity:.4f}")

        if similarity < 0.99:
            print("  WARNING: Output differs from original!")

    # Trace
    print("\n[6/6] Tracing and converting...")
    print("  Tracing model...")
    with torch.no_grad():
        traced = torch.jit.trace(text_encoder, test_tokens, strict=False)
    print("  Trace successful!")

    # Convert
    convert_to_coreml(traced, model_output)

    # Verify Core ML model
    print("\n" + "=" * 60)
    print("Verifying Core ML model...")
    print("=" * 60)
    
    import coremltools as ct
    import numpy as np
    
    mlmodel = ct.models.MLModel(str(model_output))
    
    # Run inference
    result = mlmodel.predict({"input_ids": test_tokens.numpy().astype(np.int32)})
    coreml_output = result["embedding"]
    
    print(f"  Core ML output shape: {coreml_output.shape}")
    print(f"  Core ML output norm: {np.linalg.norm(coreml_output):.4f}")
    
    # Compare to PyTorch
    pytorch_output = our_output.numpy()
    coreml_similarity = np.dot(
        pytorch_output.flatten(), 
        coreml_output.flatten()
    ) / (np.linalg.norm(pytorch_output) * np.linalg.norm(coreml_output))
    print(f"  PyTorch vs Core ML similarity: {coreml_similarity:.4f}")

    print("\n" + "=" * 60)
    print("SUCCESS")
    print("=" * 60)
    print(f"\nOutputs:")
    print(f"  Model:     {model_output}")
    print(f"  Tokenizer: {tokenizer_output}")
    print(f"\nSwift usage:")
    print(f"  1. Load tokenizer.json to implement BPE tokenization")
    print(f"  2. Tokenize text -> [Int32] of length {CONTEXT_LENGTH}")
    print(f"  3. Run model.prediction(input_ids: tokens)")
    print(f"  4. Compare embedding with image embeddings via dot product")


if __name__ == "__main__":
    main()
