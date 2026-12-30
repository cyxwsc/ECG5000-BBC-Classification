"""Prepare the ECG5000 and BBC News datasets used in the report.

The script only reads files already stored under data/raw and writes derived
files under data/processed.  It is deterministic and performs the grouped,
stratified BBC split that prevents duplicated articles from leaking across
the training, validation and test subsets.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SEED = 42

ECG_LABELS = {
    1: "N",
    2: "R-on-T PVC",
    3: "PVC",
    4: "SP/EB",
    5: "UB",
}

BBC_LABELS = ["business", "entertainment", "politics", "sport", "tech"]

ECG_SOURCE = "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/"
ECG_MIRROR = (
    "https://github.com/illinois-ipaml/MachineLearningForPhysics/tree/main/data"
)
BBC_SOURCE = "http://mlg.ucd.ie/datasets/bbc.html"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ucr_arff(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    data_pos = next(i for i, line in enumerate(lines) if line.strip().lower() == "@data")
    arr = np.loadtxt(lines[data_pos + 1 :], delimiter=",", ndmin=2)
    if arr.shape[1] != 141:
        raise ValueError(f"{path.name}: expected 140 features plus a label, got {arr.shape}")
    X = arr[:, :-1].astype(np.float64)
    y = arr[:, -1].astype(int)
    if not np.isfinite(X).all():
        raise ValueError(f"{path.name}: non-finite values found")
    return X, y


def prepare_ecg() -> dict:
    out_dir = PROCESSED / "ecg5000"
    out_dir.mkdir(parents=True, exist_ok=True)
    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    raw_files: list[dict] = []
    for name, split in [("ECG5000_TRAIN", "train"), ("ECG5000_TEST", "test")]:
        arff = RAW / "ecg5000" / f"{name}.arff"
        X, y = parse_ucr_arff(arff)
        splits[split] = (X, y)
        # Also provide the familiar UCR text layout: label in column 0.
        txt_path = RAW / "ecg5000" / f"{name}.txt"
        fmt = ["%d"] + ["%.9g"] * X.shape[1]
        np.savetxt(txt_path, np.column_stack([y, X]), fmt=fmt, delimiter=" ")
        raw_files.append(
            {"path": str(arff.relative_to(ROOT)), "sha256": sha256_file(arff)}
        )
        raw_files.append(
            {"path": str(txt_path.relative_to(ROOT)), "sha256": sha256_file(txt_path)}
        )

    X_train, y_train = splits["train"]
    X_test, y_test = splits["test"]
    assert X_train.shape == (500, 140)
    assert X_test.shape == (4500, 140)
    assert set(np.unique(y_train)) == set(ECG_LABELS)
    assert set(np.unique(y_test)) == set(ECG_LABELS)

    np.savez_compressed(
        out_dir / "ecg5000.npz",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )

    def describe(X: np.ndarray, y: np.ndarray) -> dict:
        counts = Counter(map(int, y))
        return {
            "n": int(len(y)),
            "shape": list(X.shape),
            "classes": {ECG_LABELS[k]: int(counts.get(k, 0)) for k in sorted(ECG_LABELS)},
            "missing_values": int(np.isnan(X).sum()),
            "feature_min": round(float(X.min()), 6),
            "feature_max": round(float(X.max()), 6),
            "feature_mean": round(float(X.mean()), 8),
            "feature_std": round(float(X.std()), 8),
        }

    return {
        "source": ECG_SOURCE,
        "mirror": ECG_MIRROR,
        "mirror_reason": "Original server was reachable but impractical for a 316 MB archive download.",
        "license_or_terms": "Public benchmark from the UCR Time Series Archive; cite Dau et al. (2019).",
        "labels": {str(k): v for k, v in ECG_LABELS.items()},
        "train": describe(X_train, y_train),
        "test": describe(X_test, y_test),
        "raw_files": raw_files,
        "processed_files": [
            {
                "path": str((out_dir / "ecg5000.npz").relative_to(ROOT)),
                "sha256": sha256_file(out_dir / "ecg5000.npz"),
            }
        ],
        "notes": [
            "The official UCR train/test partition is used without redistribution.",
            "Inputs are already standardized per series in the released archive; every experiment still fits its scaler on the training subset only.",
            f"{100 * (y_train == 5).sum() / len(y_train):.1f}% of training samples belong to class UB, which motivates balanced class weights and macro-averaged metrics.",
        ],
    }


def prepare_bbc() -> dict:
    raw_dir = RAW / "bbc"
    extracted = raw_dir / "bbc"
    zip_path = raw_dir / "bbc-fulltext.zip"
    if extracted.exists():
        shutil.rmtree(extracted)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (raw_dir / member.filename).resolve()
            if raw_dir.resolve() not in target.parents and target != raw_dir.resolve():
                raise ValueError(f"unsafe archive path: {member.filename}")
        zf.extractall(raw_dir)

    rows: list[dict] = []
    for path in sorted(extracted.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".txt" or path.name.upper() == "README.TXT":
            continue
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        text = text.strip()
        category = path.parent.name
        if category not in BBC_LABELS:
            raise ValueError(f"unexpected category: {category}")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        rows.append(
            {
                "doc_id": path.relative_to(extracted).as_posix(),
                "category": category,
                "label_id": BBC_LABELS.index(category),
                "text": text,
                "text_hash": digest,
                "word_count": len(text.split()),
            }
        )
    df = pd.DataFrame(rows)
    if len(df) != 2225:
        raise ValueError(f"expected 2225 BBC documents, got {len(df)}")
    df = df.sort_values("doc_id").reset_index(drop=True)

    duplicated_groups = {
        h: len(group)
        for h, group in df.groupby("text_hash")
        if len(group) > 1
    }
    n_duplicate_pairs = sum(1 for v in duplicated_groups.values() if v == 2)
    if sum(v - 1 for v in duplicated_groups.values()) != 98:
        raise ValueError("unexpected number of BBC duplicate articles")
    if (df.groupby("text_hash")["category"].nunique() > 1).any():
        raise ValueError("a duplicate group spans more than one category")

    # Twenty stratified folds are built on text-hash groups.  Whole folds are
    # assigned to each subset, giving approximately 70/15/15 while guaranteeing
    # that identical texts never appear in two subsets.
    y = df["category"].to_numpy()
    groups = df["text_hash"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    fold = np.full(len(df), -1, dtype=int)
    for fold_id, (_, valid_idx) in enumerate(sgkf.split(np.zeros(len(df)), y, groups)):
        fold[valid_idx] = fold_id
    if (fold < 0).any():
        raise ValueError("some documents were not assigned to a group fold")
    split = np.empty(len(df), dtype=object)
    split[fold < 14] = "train"
    split[(fold >= 14) & (fold < 17)] = "val"
    split[fold >= 17] = "test"
    df["split"] = split

    for left, right in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = set(df.loc[df.split == left, "text_hash"]) & set(
            df.loc[df.split == right, "text_hash"]
        )
        if overlap:
            raise ValueError(f"group leakage between {left} and {right}")

    out_dir = PROCESSED / "bbc"
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = ["doc_id", "category", "label_id", "text_hash", "word_count", "split"]
    df[columns].to_csv(out_dir / "splits.csv", index=False, encoding="utf-8")
    for name in ["train", "val", "test"]:
        df.loc[df.split == name, ["doc_id", "category", "label_id", "text"]].to_csv(
            out_dir / f"{name}.csv", index=False, encoding="utf-8"
        )

    split_counts = {
        name: {c: int(((df.split == name) & (df.category == c)).sum()) for c in BBC_LABELS}
        for name in ["train", "val", "test"]
    }
    return {
        "source": BBC_SOURCE,
        "license_or_terms": "Provided for non-commercial research use; article copyright remains with the BBC. Cite Greene and Cunningham (2006).",
        "labels": BBC_LABELS,
        "counts": {k: int(v) for k, v in df.category.value_counts().sort_index().items()},
        "split_counts": split_counts,
        "split_sizes": {k: int(v) for k, v in df.split.value_counts().items()},
        "duplicate_articles": 98,
        "duplicate_groups": n_duplicate_pairs,
        "duplicate_note": "98 pairs of byte-identical (after decoding and stripping) articles exist inside the original archive; whole hash groups were kept in one split.",
        "word_count": {
            "min": int(df.word_count.min()),
            "median": float(df.word_count.median()),
            "max": int(df.word_count.max()),
            "mean": round(float(df.word_count.mean()), 1),
        },
        "raw_files": [
            {
                "path": str(zip_path.relative_to(ROOT)),
                "sha256": sha256_file(zip_path),
            }
        ],
        "processed_files": [
            {
                "path": str((out_dir / name).relative_to(ROOT)),
                "sha256": sha256_file(out_dir / name),
            }
            for name in ["splits.csv", "train.csv", "val.csv", "test.csv"]
        ],
        "notes": [
            "The archive's README.TXT is documentation, not an article, and is excluded.",
            "No article text is shared between train, validation, and test according to SHA-256 text groups.",
            "Only the training subset is used to fit the tokenizer/vocabulary, label encoder, and neural network.",
        ],
    }


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    audit = {
        "seed": SEED,
        "ecg5000": prepare_ecg(),
        "bbc": prepare_bbc(),
    }
    (PROCESSED / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("ECG5000:", audit["ecg5000"]["train"]["n"], "train /", audit["ecg5000"]["test"]["n"], "test")
    print("ECG train class counts:", audit["ecg5000"]["train"]["classes"])
    print("BBC splits:", audit["bbc"]["split_sizes"])
    print("Wrote", PROCESSED / "data_audit.json")


if __name__ == "__main__":
    main()
