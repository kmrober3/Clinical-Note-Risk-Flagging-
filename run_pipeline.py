"""End-to-end pipeline: load data → train baseline → train BERT → evaluate → (optional) explain."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DATA_DIR, MODELS_DIR, RESULTS_DIR, TASK
from src.data.load_mimic import load_notes_and_labels
from src.eval_metrics import compute_metrics
from src.train import get_splits, train_baseline, train_bert
from evaluate import evaluate_baseline, evaluate_bert


def run_pipeline(
    data_dir: Path = DATA_DIR,
    task: str = TASK,
    train_baseline_model: bool = True,
    train_bert_model: bool = True,
    run_explanations: bool = False,
) -> None:
    """Run full pipeline and print metrics."""
    data_dir = Path(data_dir)
    if not (data_dir / "noteevents.csv").exists() and not (data_dir / "NOTEEVENTS.csv").exists():
        print("No MIMIC data found in", data_dir)
        print("Place noteevents.csv and admissions.csv (and icustays.csv for ICU task) in data/mimic/")
        print("See README for MIMIC access.")
        return

    print("Loading notes and labels...")
    df = load_notes_and_labels(data_dir, task=task)
    train, val, test = get_splits(df)
    print(f"Train {len(train)} / Val {len(val)} / Test {len(test)}")

    results = {}

    if train_baseline_model:
        print("\n--- Training baseline (TF-IDF + Logistic Regression) ---")
        baseline, _, _, _ = train_baseline(data_dir=data_dir, task=task)
        results["baseline"] = evaluate_baseline(data_dir=data_dir, task=task)
        print("Baseline:", results["baseline"])

    if train_bert_model:
        print("\n--- Training ClinicalBERT ---")
        train_bert(data_dir=data_dir, task=task)
        results["bert"] = evaluate_bert(data_dir=data_dir, task=task)
        print("BERT:", results["bert"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "pipeline_metrics.json"
    import json
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nMetrics saved to", out)

    if run_explanations:
        print("\n--- Generating explanations (set OPENAI_API_KEY for LLM) ---")
        from explain_risk import explain_top_k
        explain_top_k(data_dir=data_dir, task=task, top_k=5)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--task", type=str, default=TASK)
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--no-bert", action="store_true")
    p.add_argument("--explain", action="store_true")
    args = p.parse_args()
    run_pipeline(
        data_dir=args.data_dir,
        task=args.task,
        train_baseline_model=not args.no_baseline,
        train_bert_model=not args.no_bert,
        run_explanations=args.explain,
    )
