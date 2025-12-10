import torch
import json
import os
import urllib.request
from data_loader import InstructionDataset, custom_collate_fn
from model import GPTModel
from config import GPT_CONFIG_124M
from train import train_model_simple
import tiktoken
from functools import partial
from utils import download_and_load_gpt2, load_weights_into_gpt


def download_instruction_data(file_path="instruction-data.json"):
    if os.path.exists(file_path):
        print(f"{file_path} already exists. Skipping download.")
        return
    url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/01_main-chapter-code/instruction-data.json"
    print(f"Downloading {url}...")
    urllib.request.urlretrieve(url, file_path)
    print(f"Downloaded {file_path}")


def main():
    # --- Data Prep ---
    download_instruction_data()

    with open("instruction-data.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    tokenizer = tiktoken.get_encoding("gpt2")

    # Split (85% train, 10% val, 5% test approx)
    train_data = data[:850]
    val_data = data[850:950]
    test_data = data[950:]

    train_dataset = InstructionDataset(train_data, tokenizer)
    val_dataset = InstructionDataset(val_data, tokenizer)

    # Use partial to pre-fill arguments for the collate function
    collate_fn = partial(custom_collate_fn, device="cpu", allowed_max_length=1024)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=4, shuffle=True, drop_last=True, collate_fn=collate_fn
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=4, drop_last=False, collate_fn=collate_fn
    )

    # --- Model Setup ---
    print("Initializing model...")
    model = GPTModel(GPT_CONFIG_124M)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load pretrained weights
    print("Loading pretrained weights...")
    settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
    load_weights_into_gpt(model, params)
    print("Pretrained weights loaded.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005)

    # --- Training ---
    print("Starting instruction fine-tuning...")
    train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs=3,
        eval_freq=20,
        eval_iter=5,
        start_context="Every effort",
        tokenizer=tokenizer,
    )

    # --- Save ---
    torch.save(model.state_dict(), "model_instruction.pth")
    print("Instruction fine-tuning complete. Model saved to model_instruction.pth")


if __name__ == "__main__":
    main()
