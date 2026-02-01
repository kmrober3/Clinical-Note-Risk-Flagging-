# Clinical Note Risk Flagging

PyTorch-based NLP pipeline to **flag high-risk hospital admissions** by analyzing clinical notes. The system learns patterns associated with clinical risk and prioritizes patients for review—**not for diagnosis or treatment**. Uses MIMIC-III/IV (NOTEEVENTS, ADMISSIONS, ICUSTAYS), a baseline (TF-IDF + Logistic Regression), and a ClinicalBERT classifier, with optional LLM-generated explanations for interpretability.

---

## Disclaimer

**This model is for research and prioritization only and does not provide medical diagnoses or treatment recommendations.** It is intended to support clinical decision prioritization (e.g., which admissions to review sooner) and must not be used as a substitute for clinical judgment or as a diagnostic tool.

---

## What This Project Does

- **Reads** free-text clinical notes (MIMIC NOTEEVENTS)
- **Learns** patterns associated with clinical risk from notes + outcomes
- **Flags** patients who may need attention sooner (prioritization)
- **Explains** (optional) why a patient was flagged via LLM-generated summaries and risk phrases

### Prediction Tasks (choose one)

- **30-day readmission** (default)
- **In-hospital mortality**
- **ICU transfer risk**

Target is binary (0/1). Evaluation uses AUROC, recall, precision, F1.

---

## Data (MIMIC-III / MIMIC-IV)

You need credentialed access to [MIMIC](https://physionet.org/content/mimiciii/)/[MIMIC-IV](https://physionet.org/content/mimiciv/). Export these tables as CSV and place them under `data/mimic/`:

- **NOTEEVENTS** (or `noteevents.csv`) — free-text notes
- **ADMISSIONS** (or `admissions.csv`) — timestamps, outcomes, death flags
- **ICUSTAYS** (or `icustays.csv`) — only required for the *ICU transfer* task

Column names are normalized to lowercase in code (MIMIC-III often uses uppercase).

**Quick test without MIMIC:** run `python scripts/create_dummy_mimic.py` to generate minimal dummy CSVs in `data/mimic/` so you can run the pipeline and verify the code path. Replace with real MIMIC data for real experiments.

---

## Setup

```bash
cd Project3
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

Optional: set `OPENAI_API_KEY` for LLM-based explanations.

---

## Usage

### Full pipeline (train baseline + BERT, then evaluate)

```bash
python run_pipeline.py --data-dir data/mimic [--task readmission_30d|mortality|icu_transfer] [--explain]
```

- `--no-baseline` / `--no-bert`: skip baseline or BERT training.
- `--explain`: after evaluation, generate explanations for top-k high-risk patients (requires API key).

### Train only

- **Baseline (TF-IDF + Logistic Regression):**  
  `python -c "from train import train_baseline; train_baseline()"`
- **ClinicalBERT:**  
  `python -c "from train import train_bert; train_bert()"`

### Evaluate only

```bash
python evaluate.py [--data-dir data/mimic] [--task readmission_30d] [--baseline] [--bert] [--out output/results/metrics.json]
```

### Generate explanations for top-k high-risk patients

```bash
python explain_risk.py [--data-dir data/mimic] [--task readmission_30d] [--top-k 5] [--baseline]
```

Uses the BERT model by default; `--baseline` uses the TF-IDF model. Requires `OPENAI_API_KEY` for LLM summaries and phrase extraction.

---

## Project Layout

```
Project3/
├── config.py              # Paths, task, model and training config
├── requirements.txt
├── run_pipeline.py        # End-to-end: load → train → evaluate → (explain)
├── train.py               # Train baseline and BERT
├── evaluate.py            # Evaluate on test set (AUROC, recall, etc.)
├── explain_risk.py        # LLM explanations for top-k flagged patients
├── data/
│   └── mimic/             # Place noteevents.csv, admissions.csv, (icustays.csv) here
├── output/
│   ├── models/            # Saved baseline + BERT weights and tokenizer
│   └── results/          # metrics.json, pipeline_metrics.json
└── src/
    ├── data/             # load_mimic, clean, dataset
    ├── models/           # baseline (TF-IDF+LR), clinical_bert
    ├── eval_metrics.py   # AUROC, recall, precision, F1
    └── interpret/        # LLM explain and risk phrase extraction
```

---

## Model Architecture

- **Baseline:** TF-IDF (1–2 grams) + Logistic Regression (sklearn).
- **Main:** Clinical Note → **ClinicalBERT** encoder → dropout → dense layer → risk score (logit). Binary cross-entropy loss; optional freezing of bottom BERT layers via `config.FREEZE_BERT_LAYERS`.

---

## Interpretability (LLM)

LLMs are used **only for interpretability**, not for prediction:

- **Summarize** why a patient was flagged (clinician-readable, 2–4 sentences).
- **Extract** 3–5 short risk-related phrases from the note.

Configure provider and model in `config.py` (`LLM_PROVIDER`, `OPENAI_MODEL`).

---

## Resume Bullet

> Developed a PyTorch-based NLP model to flag high-risk hospital admissions by analyzing clinical notes, combining transformer embeddings with interpretable risk explanations to support clinical decision prioritization.

---

## Time Scope

- **MVP:** ~6–8 hours (data load, baseline, BERT, eval, README).
- **Polished:** weekend project (explanations, bias discussion, optional attention/bias analysis).

---

## Optional Stretch

- Attention heatmaps over tokens
- Bias analysis across age/demographic groups
- Compare note-only vs structured-only (e.g., vital signs) models
