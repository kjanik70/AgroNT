# AgroNT Project

A DNA language model project using InstaDeepAI's Agro-Nucleotide Transformer (1B parameters).

## Model Information

- **Model**: agro-nucleotide-transformer-1b
- **Parameters**: 1 billion
- **Context Window**: 1024 tokens (~6144 base pairs)
- **Tokenizer**: Non-overlapping 6-mer tokenizer
- **Training Data**: 48 edible plant species from Ensembl Plants

## Setup

1. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the example:
```bash
python load_model.py
```

## Project Structure

- `requirements.txt` - Python dependencies
- `load_model.py` - Basic model loading and inference example
- `README.md` - This file

## License

Model is licensed under CC-BY-NC-SA-4.0
