"""Load MIMIC-III/IV NOTEEVENTS and ADMISSIONS, join to create note → label dataset."""

from pathlib import Path
from typing import Literal, Optional

import pandas as pd

from .clean import clean_note_text


TaskType = Literal["readmission_30d", "mortality", "icu_transfer"]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase column names for MIMIC-III/IV compatibility."""
    df = df.copy()
    df.columns = [c.lower().strip() for c in df.columns]
    return df


def _find_csv(data_dir: Path, base: str) -> Path:
    """Return path to base.csv or BASE.csv (MIMIC exports vary)."""
    low = data_dir / f"{base.lower()}.csv"
    up = data_dir / f"{base.upper()}.csv"
    if low.exists():
        return low
    if up.exists():
        return up
    return low  # so missing raises below


def load_mimic_tables(
    data_dir: Path,
    noteevents_name: str = "noteevents",
    admissions_name: str = "admissions",
    icustays_name: str = "icustays",
) -> tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Load NOTEEVENTS, ADMISSIONS, and optionally ICUSTAYS from CSV."""
    notes_path = _find_csv(data_dir, noteevents_name)
    adm_path = _find_csv(data_dir, admissions_name)
    icu_path = _find_csv(data_dir, icustays_name)

    if not notes_path.exists() or not adm_path.exists():
        raise FileNotFoundError(
            f"Expected MIMIC CSVs in {data_dir}. "
            "Place noteevents.csv and admissions.csv there (and icustays.csv for ICU task). "
            "See README for MIMIC access."
        )

    notes = _normalize_columns(pd.read_csv(notes_path, nrows=None))
    admissions = _normalize_columns(pd.read_csv(adm_path, nrows=None))
    icustays = _normalize_columns(pd.read_csv(icu_path, nrows=None)) if icu_path.exists() else None
    return notes, admissions, icustays


def get_task_label(
    admissions: pd.DataFrame,
    task: TaskType,
    icustays: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Compute binary label per admission for the chosen task.
    Returns admissions with an extra column 'label' (0/1).
    """
    adm = admissions.copy()
    # Ensure datetime columns
    for col in ["admittime", "dischtime", "deathtime"]:
        if col in adm.columns:
            adm[col] = pd.to_datetime(adm[col], errors="coerce")

    if task == "readmission_30d":
        adm = adm.sort_values(["subject_id", "dischtime"])
        adm["next_admittime"] = adm.groupby("subject_id")["admittime"].shift(-1)
        adm["days_to_next"] = (adm["next_admittime"] - adm["dischtime"]).dt.total_seconds() / 86400
        adm["label"] = ((adm["days_to_next"] >= 0) & (adm["days_to_next"] <= 30)).astype(int)
        adm = adm.drop(columns=["next_admittime", "days_to_next"], errors="ignore")
    elif task == "mortality":
        # In-hospital death: MIMIC-III has hospital_expire_flag; MIMIC-IV has deathtime
        if "hospital_expire_flag" in adm.columns:
            adm["label"] = adm["hospital_expire_flag"].fillna(0).astype(int)
        elif "deathtime" in adm.columns:
            adm["label"] = adm["deathtime"].notna().astype(int)
        else:
            adm["label"] = 0
    elif task == "icu_transfer":
        if icustays is None:
            raise ValueError("ICU transfer task requires icustays table.")
        # Mark admissions that have at least one ICU stay
        has_icu = icustays.groupby("hadm_id").size().reindex(adm["hadm_id"]).fillna(0) > 0
        adm["label"] = has_icu.astype(int).values
    else:
        raise ValueError(f"Unknown task: {task}")

    return adm


def aggregate_notes_by_admission(
    notes: pd.DataFrame,
    note_categories: Optional[list[str]] = None,
    prefer_category: Optional[str] = "Discharge summary",
) -> pd.DataFrame:
    """
    One row per hadm_id: concatenate note text (optionally filter by category).
    Prefer discharge summary if present; else concatenate others.
    """
    if "hadm_id" not in notes.columns:
        # Some notes may not have hadm_id (outpatient); drop for admission-level prediction
        notes = notes.dropna(subset=["hadm_id"])
    if note_categories:
        notes = notes[notes["category"].astype(str).str.strip().isin(note_categories)]
    notes = notes.dropna(subset=["text"])
    notes["text"] = notes["text"].astype(str)

    # Prefer single discharge summary; else concat all
    if prefer_category:
        ds = notes[notes["category"].astype(str).str.strip() == prefer_category]
        ds_agg = ds.groupby("hadm_id")["text"].apply(lambda x: " ".join(x)).reset_index()
        ds_agg.columns = ["hadm_id", "text"]
        other = notes[notes["category"].astype(str).str.strip() != prefer_category]
        other_agg = other.groupby("hadm_id")["text"].apply(lambda x: " ".join(x)).reset_index()
        other_agg.columns = ["hadm_id", "text_other"]
        merged = ds_agg.merge(other_agg, on="hadm_id", how="outer")
        merged["text"] = merged["text"].fillna("") + " " + merged["text_other"].fillna("")
        merged["text"] = merged["text"].str.strip()
        agg = merged[["hadm_id", "text"]]
    else:
        agg = notes.groupby("hadm_id")["text"].apply(lambda x: " ".join(x)).reset_index()
    return agg


def load_notes_and_labels(
    data_dir: Path,
    task: TaskType = "readmission_30d",
    note_categories: Optional[list[str]] = None,
    noteevents_name: str = "noteevents",
    admissions_name: str = "admissions",
    icustays_name: str = "icustays",
) -> pd.DataFrame:
    """
    Load MIMIC tables, compute labels, join notes per admission.
    Returns DataFrame with columns: hadm_id, subject_id, text, label, (optional adm columns).
    """
    notes, admissions, icustays = load_mimic_tables(
        data_dir, noteevents_name, admissions_name, icustays_name
    )
    admissions = get_task_label(admissions, task, icustays)
    notes_agg = aggregate_notes_by_admission(notes, note_categories=note_categories)
    df = admissions.merge(notes_agg, on="hadm_id", how="inner")
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].apply(lambda t: clean_note_text(str(t)))
    df = df[df["text"].str.len() > 50]  # Drop very short notes
    return df.reset_index(drop=True)
