#!/usr/bin/env python3
"""
AgroNT Model Loading and Inference Example

This script demonstrates how to load and use the Agro-Nucleotide Transformer model
for DNA sequence analysis.
"""

from transformers import AutoModelForMaskedLM, AutoTokenizer
import torch
import numpy as np


def load_model():
    """Load the AgroNT model and tokenizer."""
    print("Loading AgroNT model...")
    model_name = 'InstaDeepAI/agro-nucleotide-transformer-1b'

    model = AutoModelForMaskedLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f"Model loaded successfully!")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Model parameters: ~1B")

    return model, tokenizer


def run_inference(model, tokenizer, sequences):
    """
    Run inference on DNA sequences.

    Args:
        model: The loaded AgroNT model
        tokenizer: The loaded tokenizer
        sequences: List of DNA sequences

    Returns:
        embeddings: Hidden state embeddings
        logits: Model output logits
    """
    print(f"\nRunning inference on {len(sequences)} sequences...")

    # Tokenize sequences
    batch_tokens = tokenizer(sequences, padding="longest")['input_ids']
    torch_batch_tokens = torch.tensor(batch_tokens)
    attention_mask = torch_batch_tokens != tokenizer.pad_token_id

    # Run model inference
    with torch.no_grad():
        outputs = model(
            torch_batch_tokens,
            attention_mask=attention_mask,
            output_hidden_states=True
        )

    # Extract embeddings and logits
    embeddings = outputs['hidden_states'][-1].detach().numpy()
    logits = outputs['logits'].detach().numpy()

    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Logits shape: {logits.shape}")

    return embeddings, logits


def main():
    """Main execution function."""
    # Load model and tokenizer
    model, tokenizer = load_model()

    # Example DNA sequences
    sequences = [
        'ATATACGGCCGNC',
        'GGGTATCGCTTCCGAC',
        'ATCGATCGATCGATCG'
    ]

    print("\nInput sequences:")
    for i, seq in enumerate(sequences, 1):
        print(f"  {i}. {seq}")

    # Run inference
    embeddings, logits = run_inference(model, tokenizer, sequences)

    print("\nInference completed successfully!")
    print("\nYou can now use the embeddings for downstream tasks such as:")
    print("  - Sequence classification")
    print("  - Gene prediction")
    print("  - Functional annotation")
    print("  - Phylogenetic analysis")


if __name__ == "__main__":
    main()
