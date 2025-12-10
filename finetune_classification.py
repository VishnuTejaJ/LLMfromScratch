import torch
import urllib.request
import zipfile
import os
from pathlib import Path
import pandas as pd
from data_loader import SpamDataset
from model import GPTModel
from config import GPT_CONFIG_124M
from utils import download_and_load_gpt2, load_weights_into_gpt


def download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path):
    if data_file_path.exists():
        print(f"{data_file_path} already exists. Skipping download.")
        return

    if not os.path.exists(zip_path):
        print(f"Downloading {url}...")
        with urllib.request.urlopen(url) as response:
            with open(zip_path, "wb") as out_file:
                out_file.write(response.read())

    print("Unzipping data...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)

    original_file_path = Path(extracted_path) / "SMSSpamCollection"
    os.rename(original_file_path, data_file_path)
    print(f"File saved as {data_file_path}")


def calc_class_loss(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    # Use only the last token's logits for classification
    logits = logits[:, -1, :]
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss


def train_classifier_simple(
    model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter
):
    model.train()
    global_step = -1

    for epoch in range(num_epochs):
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_class_loss(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            global_step += 1

            if global_step % eval_freq == 0:
                print(
                    f"Epoch {epoch+1} (Step {global_step}): Train loss {loss.item():.3f}"
                )


def main():
    # --- Data Preparation ---
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    zip_path = "sms_spam_collection.zip"
    extracted_path = "sms_spam_collection"
    data_file_path = Path(extracted_path) / "SMSSpamCollection.tsv"

    download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)

    print("Preprocessing data...")
    df = pd.read_csv(data_file_path, sep="\t", header=None, names=["Label", "Text"])

    # Balanced subsampling
    num_spam = df[df["Label"] == "spam"].shape[0]
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)
    balanced_df = pd.concat([ham_subset, df[df["Label"] == "spam"]])
    balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})

    # Save temp csv for dataset loader
    train_csv = "train_spam.csv"
    balanced_df.to_csv(train_csv, index=None)

    # --- Tokenizer & Loader ---
    import tiktoken

    tokenizer = tiktoken.get_encoding("gpt2")

    train_dataset = SpamDataset(train_csv, tokenizer)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=8, shuffle=True, drop_last=True
    )

    # --- Model Setup ---
    print("Initializing model...")
    model = GPTModel(GPT_CONFIG_124M)

    # Load pretrained weights
    print("Loading pretrained weights...")
    settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
    load_weights_into_gpt(model, params)
    print("Pretrained weights loaded.")

    # Freeze all layers first
    for param in model.parameters():
        param.requires_grad = False

    # Replace output head for classification (2 classes: ham, spam)
    torch.manual_seed(123)
    model.out_head = torch.nn.Linear(in_features=768, out_features=2)

    # Unfreeze the last block and final norm for fine-tuning
    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True
    for param in model.final_norm.parameters():
        param.requires_grad = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

    # --- Training ---
    print("Starting classification fine-tuning...")
    train_classifier_simple(
        model,
        train_loader,
        None,
        optimizer,
        device,
        num_epochs=5,
        eval_freq=10,
        eval_iter=5,
    )

    # --- Save ---
    torch.save(model.state_dict(), "model_classifier.pth")
    print("Classification fine-tuning complete. Model saved to model_classifier.pth")

    # Cleanup temp csv
    if os.path.exists(train_csv):
        os.remove(train_csv)


if __name__ == "__main__":
    main()
