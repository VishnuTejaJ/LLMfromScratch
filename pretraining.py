import torch
import tiktoken
from config import GPT_CONFIG_124M
from model import GPTModel
from train import train_model_simple
from data_loader import create_dataloader_v1
import os


def main():
    # --- Configuration ---
    file_path = "the-verdict.txt"
    batch_size = 2
    max_length = 256
    stride = 256
    num_epochs = 1
    learning_rate = 5e-4

    # --- Check for Data ---
    if not os.path.exists(file_path):
        print(
            f"Error: {file_path} not found. Please ensure the training text file is present."
        )
        return

    print("Loading data...")
    with open(file_path, "r", encoding="utf-8") as f:
        text_data = f.read()

    # --- Tokenizer & Data Loaders ---
    tokenizer = tiktoken.get_encoding("gpt2")

    # Train/Val split (90/10)
    train_ratio = 0.90
    split_idx = int(train_ratio * len(text_data))

    train_loader = create_dataloader_v1(
        text_data[:split_idx],
        batch_size=batch_size,
        max_length=max_length,
        stride=stride,
        drop_last=True,
        shuffle=True,
    )

    val_loader = create_dataloader_v1(
        text_data[split_idx:],
        batch_size=batch_size,
        max_length=max_length,
        stride=stride,
        drop_last=False,
        shuffle=False,
    )

    # --- Model Initialization ---
    print("Initializing model...")
    model = GPTModel(GPT_CONFIG_124M)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.1
    )

    # --- Training ---
    print(f"Starting pretraining on {device}...")
    train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device=device,
        num_epochs=num_epochs,
        eval_freq=5,
        eval_iter=1,
        start_context="Every effort",
        tokenizer=tokenizer,
    )

    # --- Save Model ---
    output_file = "model_pretrained.pth"
    torch.save(model.state_dict(), output_file)
    print(f"Pretraining complete. Model saved to {output_file}")


if __name__ == "__main__":
    main()
