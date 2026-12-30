"""Fast integrity checks for the submitted data, results and artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "base_ecg"
BONUS = ROOT / "results" / "bonus_bbc"


def test_ecg_data_shape_and_labels() -> None:
    data = np.load(ROOT / "data" / "processed" / "ecg5000" / "ecg5000.npz")
    assert data["X_train"].shape == (500, 140)
    assert data["X_test"].shape == (4500, 140)
    assert set(np.unique(data["y_train"])) == {1, 2, 3, 4, 5}
    assert int((data["y_train"] == 5).sum()) == 2
    assert int((data["y_test"] == 5).sum()) == 22
    assert np.isfinite(data["X_train"]).all() and np.isfinite(data["X_test"]).all()


def test_ecg_model_selection_and_metrics() -> None:
    summary = json.loads((BASE / "summary.json").read_text(encoding="utf-8"))
    assert summary["best_baseline"] == "rbf_svm"
    config = json.loads((BASE / "best_model_config.json").read_text(encoding="utf-8"))
    assert config["pca_components"] == 20
    assert config["C"] == 10.0
    assert config["gamma"] == 0.005
    assert config["class_weight"] is None
    test = pd.read_csv(BASE / "metrics_test_all.csv").set_index("model")
    assert len(test) == 5
    assert test.loc["rbf_svm_pca_tuned", "accuracy"] > test.loc["rbf_svm", "accuracy"]
    assert test.loc["rbf_svm_pca_tuned", "f1_macro"] > test.loc["rbf_svm", "f1_macro"]
    assert 0.935 < test.loc["rbf_svm_pca_tuned", "accuracy"] < 0.945
    assert 0.59 < test.loc["rbf_svm_pca_tuned", "f1_macro"] < 0.61
    tuning = pd.read_csv(BASE / "tuning_svm_pca_results.csv")
    assert len(tuning) == 480
    assert tuning.iloc[0]["pca_components"] == 20
    assert tuning.iloc[0]["cv_f1_macro"] >= tuning["cv_f1_macro"].max() - 1e-12


def test_ecg_confusion_and_predictions_are_consistent() -> None:
    pred = pd.read_csv(BASE / "test_predictions_rbf_svm_pca_tuned.csv")
    assert len(pred) == 4500
    cm = pd.read_csv(BASE / "confusion_matrix_optimized.csv", index_col=0)
    assert cm.to_numpy().sum() == 4500
    assert int(cm.loc["UB", "UB"]) == 1
    kmeans = pd.read_csv(BASE / "test_predictions_kmeans.csv")
    assert len(kmeans) == 4500
    assert kmeans["mapped_label"].nunique() == 5
    km_metrics = pd.read_csv(BASE / "metrics_unsupervised_kmeans.csv").iloc[0]
    assert 0.45 < km_metrics["test_adjusted_rand_index"] < 0.53
    assert 0.50 < km_metrics["test_normalized_mutual_info"] < 0.56


def test_bbc_split_and_no_text_leakage() -> None:
    splits = pd.read_csv(ROOT / "data" / "processed" / "bbc" / "splits.csv")
    assert len(splits) == 2225
    assert splits["split"].value_counts().to_dict() == {"train": 1558, "test": 334, "val": 333}
    group_sets = {
        s: set(splits.loc[splits.split == s, "text_hash"]) for s in ["train", "val", "test"]
    }
    assert not (group_sets["train"] & group_sets["val"])
    assert not (group_sets["train"] & group_sets["test"])
    assert not (group_sets["val"] & group_sets["test"])
    assert (splits.groupby("text_hash")["category"].nunique() == 1).all()
    assert int((splits["text_hash"].value_counts() == 2).sum()) == 98
    vocab = json.loads((BONUS / "vocab.json").read_text(encoding="utf-8"))
    assert len(vocab) == 16358
    assert vocab["<pad>"] == 0 and vocab["<unk>"] == 1
    pre = json.loads((BONUS / "preprocessing_report.json").read_text(encoding="utf-8"))
    assert pre["max_len"] == 512
    assert pre["vocab_fit_on"] == "training split only"


def test_bbc_selection_and_metrics() -> None:
    summary = json.loads((BONUS / "summary.json").read_text(encoding="utf-8"))
    assert summary["selected_candidate"] == "C10_embedding256"
    assert summary["selected_config"]["embedding_dim"] == 256
    assert summary["selected_config"]["num_filters"] == 64
    search = pd.read_csv(BONUS / "search_results.csv")
    assert len(search) == 12
    assert search.iloc[0]["candidate_id"] == "C10_embedding256"
    assert abs(search.iloc[0]["val_f1_ensemble"] - 0.976390) < 0.002
    base_test = summary["baseline_ensemble"]["test_metrics"]
    opt_test = summary["optimized_ensemble"]["test_metrics"]
    assert opt_test["accuracy"] > base_test["accuracy"]
    assert opt_test["f1_macro"] > base_test["f1_macro"]
    assert opt_test["accuracy"] > 0.97
    assert opt_test["f1_macro"] > 0.97
    assert summary["optimized_ensemble"]["val_metrics"]["f1_macro"] > summary["baseline_ensemble"]["val_metrics"]["f1_macro"]
    assert len(pd.read_csv(BONUS / "per_seed_metrics.csv")) == 10
    report = pd.read_csv(BONUS / "classification_report_optimized_ensemble.csv")
    assert "macro avg" in set(report["class"])


def test_required_artifacts_exist() -> None:
    relative = [
        "scripts/00_prepare_data.py",
        "scripts/01_base_ecg5000.py",
        "scripts/02_bonus_bbc_textcnn.py",
        "scripts/03_bbc_overview_figure.py",
        "scripts/04_generate_report.py",
        "README.md",
        "requirements.txt",
        "results/base_ecg/best_svm_pca_model.joblib",
        "results/base_ecg/tuning_svm_pca_results.csv",
        "results/bonus_bbc/search_results.csv",
        "results/bonus_bbc/textcnn_baseline_seed42.pt",
        "results/bonus_bbc/textcnn_optimized_seed42.pt",
        "results/bonus_bbc/summary.json",
        "data/processed/data_audit.json",
        "data/raw/bbc/bbc-fulltext.zip",
    ]
    for rel in relative:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 0, rel


def test_report_files_if_present() -> None:
    docx = list((ROOT / "report").glob("*.docx"))
    pdf = list((ROOT / "report").glob("*.pdf"))
    if not docx or not pdf:
        pytest.skip("report not generated yet")
    assert docx[0].stat().st_size > 200_000
    assert pdf[0].stat().st_size > 200_000
    from pypdf import PdfReader

    reader = PdfReader(str(pdf[0]))
    assert len(reader.pages) >= 20
    text = "\n".join((p.extract_text() or "") for p in reader.pages[:5])
    assert "https://github.com/cyxwsc/ECG5000-BBC-Classification" in text.replace("\n", "")
