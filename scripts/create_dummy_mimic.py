"""Create minimal dummy MIMIC CSVs for testing the pipeline (no real PHI)."""

from pathlib import Path

import pandas as pd

# Run from project root: python scripts/create_dummy_mimic.py
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "mimic"
DATA_DIR.mkdir(parents=True, exist_ok=True)

N = 200  # small set for quick test

# Minimal NOTEEVENTS-like: subject_id, hadm_id, charttime, category, text
notes = pd.DataFrame({
    "subject_id": list(range(1, N + 1)) * 2,
    "hadm_id": [i for i in range(1000, 1000 + N)] * 2,
    "charttime": pd.date_range("2020-01-01", periods=N * 2, freq="h").tolist(),
    "category": ["Discharge summary"] * N + ["Nursing"] * N,
    "text": [
        "Patient admitted with chest pain. History of diabetes and hypertension. "
        "Discharged in stable condition. Follow up in 2 weeks."
    ] * (N * 2),
})
notes.to_csv(DATA_DIR / "noteevents.csv", index=False)
print("Wrote", DATA_DIR / "noteevents.csv")

# Minimal ADMISSIONS-like: subject_id, hadm_id, admittime, dischtime, hospital_expire_flag
# Simulate ~20% readmission and ~5% mortality for labels
import random
random.seed(42)
admissions = []
for i in range(N):
    hadm_id = 1000 + i
    subject_id = i + 1
    admittime = pd.Timestamp("2020-01-01") + pd.Timedelta(days=i % 30)
    dischtime = admittime + pd.Timedelta(days=random.randint(2, 10))
    # Dummy 30d readmission label
    readm = 1 if random.random() < 0.2 else 0
    # Dummy mortality
    death = 1 if random.random() < 0.05 else 0
    admissions.append({
        "subject_id": subject_id,
        "hadm_id": hadm_id,
        "admittime": admittime,
        "dischtime": dischtime,
        "deathtime": pd.NaT if death == 0 else dischtime,
        "hospital_expire_flag": death,
    })
adm = pd.DataFrame(admissions)
adm.to_csv(DATA_DIR / "admissions.csv", index=False)
print("Wrote", DATA_DIR / "admissions.csv")
print("Dummy data created. Run: python run_pipeline.py --data-dir", DATA_DIR)
