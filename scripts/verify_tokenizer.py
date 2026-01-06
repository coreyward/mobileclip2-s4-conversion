
import open_clip
import torch
import json

def get_tokens(text):
    # MobileCLIP2-S4 uses the standard CLIP tokenizer (ViT-B-32/etc)
    tokenizer = open_clip.get_tokenizer("MobileCLIP2-S4")
    tokens = tokenizer(text)
    return tokens[0].tolist()

test_queries = [
    "a screenshot of a website",
    "source code in a text editor",
    "mountain landscape",
    "chat message from Sarah",
    "don't forget to buy milk" # Test with apostrophe/contraction
]

results = {}
for q in test_queries:
    results[q] = get_tokens(q)

print(json.dumps(results, indent=2))
