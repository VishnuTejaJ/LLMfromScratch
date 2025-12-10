# Building an LLM from Scratch

This repository contains a modular implementation of a Large Language Model (LLM) built from scratch using PyTorch, based on the architecture of GPT-2. The code is structured to be educational, clean, and easy to understand.

## Project Structure

- **`model.py`**: Defines the GPT architecture, including `GPTModel`, `TransformerBlock`, `MultiHeadAttention`, `LayerNorm`, and `GELU` activation.
- **`data_loader.py`**: Handles text tokenization and creates PyTorch DataLoaders using a sliding window approach.
- **`train.py`**: Contains the training loop, loss calculation (`calc_loss_batch`, `calc_loss_loader`), and evaluation logic.
- **`generate.py`**: Implements text generation strategies, including simple greedy decoding and advanced sampling (temperature, top-k).
- **`utils.py`**: Utilities for downloading pretrained GPT-2 weights from OpenAI and loading them into the model.
- **`config.py`**: Configuration dictionaries for different GPT-2 model sizes (124M, 355M, etc.).

## Installation

1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 2. Pretrain the Model (LLM)

To pretrain the GPT model on the "The Verdict" dataset:

```bash
python pretraining.py
```

### 3. Fine-tune for Classification

To fine-tune the model to classify SMS spam:

```bash
python finetune_classification.py
```

This script will automatically download the SMS Spam Collection dataset and train a classifier head.

### 4. Fine-tune for Instructions

To fine-tune the model to follow instructions (Alpaca-style):

```bash
python finetune_instruction.py
```

This script downloads the instruction dataset and trains the model using the instruction fine-tuning pipeline.

## Generating Text

You can use the `generate.py` module directly or inspect individual scripts to see generation examples.

```python
from model import GPTModel
from config import GPT_CONFIG_124M
from generate import generate_text_simple
import torch

model = GPTModel(GPT_CONFIG_124M)
# ... load best weights ...
# context = ...
# out = generate_text_simple(model, idx=context, max_new_tokens=10, context_size=1024)
```

# Setup

```python
tokenizer = tiktoken.get_encoding("gpt2")
with open("the-verdict.txt", "r", encoding="utf-8") as f:
text_data = f.read()
```

# Create DataLoaders

```python
train_loader = create_dataloader_v1(text_data, batch_size=2, max_length=256, stride=256)
val_loader = create_dataloader_v1(text_data, batch_size=2, max_length=256, stride=256)
```

# Initialize Model

```python
model = GPTModel(GPT_CONFIG_124M)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
```

# Train

```python
train_model_simple(
model, train_loader, val_loader, optimizer,
device=torch.device("cpu"),
num_epochs=10, eval_freq=5, eval_iter=5,
start_context="Every effort moves you",
tokenizer=tokenizer
)
```

### Loading Pretrained Weights

You can load original GPT-2 weights into the model:

```python
from utils import download_and_load_gpt2, load_weights_into_gpt
from model import GPTModel
from config import GPT_CONFIG_124M

# Download and load weights
settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")

# Initialize model and load weights
model = GPTModel(GPT_CONFIG_124M)
load_weights_into_gpt(model, params)
model.eval()
````

### Text Generation

```python
from generate import generate, text_to_token_ids, token_ids_to_text
import torch
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")
context = "Deep learning is"
token_ids = generate(
    model=model,
    idx=text_to_token_ids(context, tokenizer),
    max_new_tokens=20,
    context_size=1024
)
print(token_ids_to_text(token_ids, tokenizer))
```

## Acknowledgements

This code is inspired by the "Build a Large Language Model (From Scratch)" book and related educational resources.
