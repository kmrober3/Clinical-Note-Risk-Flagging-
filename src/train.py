"""Training scripts: baseline and PyTorch ClinicalBERT."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from config import (
    BASELINE_MAX_FEATURES,
    BASELINE_MIN_DF,
    BATCH_SIZE,
    DATA_DIR,
    EPOCHS,
    LR,
    MAX_NOTE_LENGTH,
    MODELS_DIR,
    RANDOM_SEED,
    TEST_SIZE,
    VAL_SIZE,
    WARMUP_RATIO,
)
from src.data.load_mimic import load_notes_and_labels
from src.data.dataset import NoteDataset
from src.models.baseline import BaselineTFIDF
from src.models.clinical_bert import ClinicalBERTClassifier, get_bert_tokenizer


def set_seed(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_splits(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    seed: int = RANDOM_SEED,
):
    """Train / val / test stratified split."""
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["label"]
    )
    val_ratio = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_ratio, random_state=seed, stratify=train_val["label"]
    )
    return train, val, test


def train_baseline(
    data_dir: Optional[Path] = None,
    task: str = "readmission_30d",
    save_path: Optional[Path] = None,
) -> tuple[BaselineTFIDF, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train TF-IDF + Logistic Regression baseline."""
    set_seed()
    data_dir = data_dir or DATA_DIR
    save_path = save_path or MODELS_DIR / "baseline_tfidf.pkl"

    df = load_notes_and_labels(data_dir, task=task)
    train, val, test = get_splits(df)

    model = BaselineTFIDF(
        max_features=BASELINE_MAX_FEATURES,
        min_df=BASELINE_MIN_DF,
        random_state=RANDOM_SEED,
    )
    model.fit(train["text"].tolist(), train["label"].tolist())
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    return model, train, val, test


def train_bert(
    data_dir: Optional[Path] = None,
    task: str = "readmission_30d",
    model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
    max_length: int = MAX_NOTE_LENGTH,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    warmup_ratio: float = WARMUP_RATIO,
    freeze_bert_layers: int = 0,
    save_dir: Optional[Path] = None,
    device: Optional[str] = None,
) -> tuple[ClinicalBERTClassifier, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train ClinicalBERT classifier."""
    set_seed()
    data_dir = data_dir or DATA_DIR
    save_dir = save_dir or MODELS_DIR
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    df = load_notes_and_labels(data_dir, task=task)
    train, val, test = get_splits(df)

    tokenizer = get_bert_tokenizer(model_name)
    train_ds = NoteDataset(
        train["text"].tolist(),
        train["label"].tolist(),
        tokenizer,
        max_length=max_length,
    )
    val_ds = NoteDataset(
        val["text"].tolist(),
        val["label"].tolist(),
        tokenizer,
        max_length=max_length,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = ClinicalBERTClassifier(
        model_name=model_name,
        num_labels=1,
        dropout=0.1,
        freeze_bert_layers=freeze_bert_layers,
    )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    num_training_steps = len(train_loader) * epochs
    num_warmup_steps = int(num_training_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps
    )
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].float().to(device)
            optimizer.zero_grad()
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        print(f"Epoch {epoch+1} avg loss: {total_loss / len(train_loader):.4f}")

    # Save model state and tokenizer
    torch.save(model.state_dict(), save_dir / "clinical_bert.pt")
    tokenizer.save_pretrained(save_dir)
    return model, train, val, test
