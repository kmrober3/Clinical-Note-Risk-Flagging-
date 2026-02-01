"""Evaluate baseline and/or PyTorch model on test set (AUROC, recall, etc.)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import DATA_DIR, MODELS_DIR, RANDOM_SEED, RESULTS_DIR, TASK
from src.data.load_mimic import load_notes_and_labels
from src.data.dataset import NoteDataset
from src.models.baseline import BaselineTFIDF
from src.models.clinical_bert import ClinicalBERTClassifier
from src.eval_metrics import compute_metrics
from src.train import get_splits


def evaluate_baseline(
    data_dir: Path = DATA_DIR,
    task: str = TASK,
    model_path: Path = MODELS_DIR / "baseline_tfidf.pkl",
) -> dict:
    """Load baseline, run on test split, return metrics."""
    df = load_notes_and_labels(data_dir, task=task)
    _, _, test = get_splits(df)
    model = BaselineTFIDF.load(model_path)
    y_true = test["label"].values
    y_prob = model.predict_proba(test["text"].tolist())
    y_pred = (y_prob >= 0.5).astype(int)
    return compute_metrics(y_true, y_pred, y_prob)


def evaluate_bert(
    data_dir: Path = DATA_DIR,
    task: str = TASK,
    model_dir: Path = MODELS_DIR,
    batch_size: int = 16,
    device: Optional[str] = None,
) -> dict:
    """Load BERT model, run on test split, return metrics."""
    from config import BERT_MODEL, MAX_NOTE_LENGTH

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_notes_and_labels(data_dir, task=task)
    _, _, test = get_splits(df)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = ClinicalBERTClassifier(model_name=BERT_MODEL)
    state = torch.load(model_dir / "clinical_bert.pt", map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    ds = NoteDataset(
        test["text"].tolist(),
        test["label"].tolist(),
        tokenizer,
        max_length=MAX_NOTE_LENGTH,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    probs = []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            p = torch.sigmoid(logits).cpu().numpy()
            probs.extend(p.tolist())
    y_prob = np.array(probs)
    y_true = test["label"].values
    y_pred = (y_prob >= 0.5).astype(int)
    return compute_metrics(y_true, y_pred, y_prob)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--task", type=str, default=TASK)
    parser.add_argument("--baseline", action="store_true", help="Evaluate baseline")
    parser.add_argument("--bert", action="store_true", help="Evaluate BERT")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "metrics.json")
    args = parser.parse_args()
    args.out = Path(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    results = {}
    if args.baseline:
        results["baseline"] = evaluate_baseline(args.data_dir, args.task)
    if args.bert:
        results["bert"] = evaluate_bert(args.data_dir, args.task)
    if not results:
        results["baseline"] = evaluate_baseline(args.data_dir, args.task)
        results["bert"] = evaluate_bert(args.data_dir, args.task)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
