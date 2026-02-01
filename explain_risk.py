"""Generate clinician-readable explanations for top-k high-risk flagged patients (LLM)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import DATA_DIR, EXPLAIN_TOP_K, LLM_PROVIDER, MODELS_DIR, TASK
from src.data.load_mimic import load_notes_and_labels
from src.data.dataset import NoteDataset
from src.models.baseline import BaselineTFIDF
from src.models.clinical_bert import ClinicalBERTClassifier
from src.interpret.explain import explain_risk_with_llm, extract_risk_phrases
from src.train import get_splits


def get_bert_probs(df: pd.DataFrame, model_dir: Path, device: str = "cpu") -> np.ndarray:
    """Run BERT model on df['text'] and return risk probabilities."""
    from config import BERT_MODEL, MAX_NOTE_LENGTH
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = ClinicalBERTClassifier(model_name=BERT_MODEL)
    state = torch.load(model_dir / "clinical_bert.pt", map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    ds = NoteDataset(df["text"].tolist(), df["label"].tolist(), tokenizer, max_length=MAX_NOTE_LENGTH)
    loader = DataLoader(ds, batch_size=16, shuffle=False)
    probs = []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return np.array(probs)


def explain_top_k(
    data_dir: Path = DATA_DIR,
    task: str = TASK,
    top_k: int = EXPLAIN_TOP_K,
    use_bert: bool = True,
    provider: str = LLM_PROVIDER,
) -> None:
    """Flag top-k high-risk admissions and generate LLM explanations."""
    data_dir = Path(data_dir)
    df = load_notes_and_labels(data_dir, task=task)
    train, val, test = get_splits(df)
    # Use test set for explanation
    if use_bert and (MODELS_DIR / "clinical_bert.pt").exists():
        probs = get_bert_probs(test, MODELS_DIR)
    else:
        model = BaselineTFIDF.load(MODELS_DIR / "baseline_tfidf.pkl")
        probs = model.predict_proba(test["text"].tolist())
    test = test.copy()
    test["risk_score"] = probs
    top = test.nlargest(top_k, "risk_score")

    print(f"Top-{top_k} high-risk admissions (risk score):")
    for i, row in top.iterrows():
        print(f"  hadm_id={row['hadm_id']} score={row['risk_score']:.3f}")
        summary = explain_risk_with_llm(row["text"], row["risk_score"], provider=provider)
        print(f"  Summary: {summary}")
        phrases = extract_risk_phrases(row["text"], provider=provider)
        print(f"  Risk phrases: {phrases}")
        print()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--task", type=str, default=TASK)
    p.add_argument("--top-k", type=int, default=EXPLAIN_TOP_K)
    p.add_argument("--baseline", action="store_true", help="Use baseline instead of BERT")
    args = p.parse_args()
    explain_top_k(
        data_dir=args.data_dir,
        task=args.task,
        top_k=args.top_k,
        use_bert=not args.baseline,
    )
