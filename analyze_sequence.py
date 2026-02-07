#!/usr/bin/env python3
"""
Interactive DNA Sequence Analysis Tool

Analyze DNA sequences using the AgroNT model with detailed token-level information.
"""

from transformers import AutoModelForMaskedLM, AutoTokenizer
import torch
import sys


def analyze_sequence(model, tokenizer, sequence):
    """
    Analyze a single DNA sequence and display detailed information.

    Args:
        model: The loaded AgroNT model
        tokenizer: The loaded tokenizer
        sequence: DNA sequence string
    """
    print(f"\n{'='*60}")
    print(f"Analyzing sequence: {sequence}")
    print(f"Length: {len(sequence)} base pairs")
    print(f"{'='*60}\n")

    # Tokenize
    inputs = tokenizer([sequence], padding="longest", return_tensors="pt")
    tokens = inputs['input_ids']
    attention_mask = inputs['attention_mask']

    # Decode tokens to see the tokenization
    decoded_tokens = [tokenizer.decode([t]) for t in tokens[0]]
    print("Tokenization:")
    for i, token in enumerate(decoded_tokens):
        print(f"  {i}: {token}")

    # Run inference
    with torch.no_grad():
        outputs = model(
            tokens,
            attention_mask=attention_mask,
            output_hidden_states=True
        )

    embeddings = outputs['hidden_states'][-1][0].numpy()
    logits = outputs['logits'][0].numpy()

    print(f"\nModel Output:")
    print(f"  Embedding dimension: {embeddings.shape[-1]}")
    print(f"  Number of tokens: {embeddings.shape[0]}")
    print(f"  Logits shape: {logits.shape}")

    # Get top predictions for masked positions
    print(f"\nTop predicted tokens at each position:")
    for i in range(min(5, len(logits))):
        top_k = torch.topk(torch.tensor(logits[i]), k=3)
        print(f"\n  Position {i} (current: {decoded_tokens[i]}):")
        for score, idx in zip(top_k.values, top_k.indices):
            predicted_token = tokenizer.decode([idx])
            print(f"    {predicted_token} (score: {score:.2f})")


def main():
    """Main execution function."""
    print("Loading AgroNT model...")
    model_name = 'InstaDeepAI/agro-nucleotide-transformer-1b'

    model = AutoModelForMaskedLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print("Model loaded successfully!\n")

    # Check if sequence provided as command line argument
    if len(sys.argv) > 1:
        sequence = sys.argv[1].upper()
        analyze_sequence(model, tokenizer, sequence)
    else:
        # Interactive mode
        print("Interactive DNA Sequence Analysis")
        print("Enter DNA sequences to analyze (or 'quit' to exit)\n")

        while True:
            try:
                user_input = input("Enter DNA sequence: ").strip()

                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break

                if not user_input:
                    continue

                # Clean and validate sequence
                sequence = user_input.upper()
                valid_bases = set('ATCGN')
                if not all(base in valid_bases for base in sequence):
                    print("Warning: Sequence contains invalid bases. Using only A, T, C, G, N")
                    sequence = ''.join(base for base in sequence if base in valid_bases)

                if len(sequence) == 0:
                    print("Error: No valid sequence to analyze")
                    continue

                analyze_sequence(model, tokenizer, sequence)

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")


if __name__ == "__main__":
    main()
