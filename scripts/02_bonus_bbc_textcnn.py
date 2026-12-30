"""Bonus task: deep learning text classification on the BBC News dataset.

Final protocol
--------------
* 2,225 articles, five near-balanced categories.
* 98 pairs of identical articles are kept in the same subset by a text-hash
  grouped, stratified 70/15/15 split (1,558 / 333 / 334).
* Vocabulary and tokenizer are fit on the training subset only.
* TextCNN baseline: 128-d embeddings, 100 filters for kernels (3,4,5),
  dropout 0.5, lr 1e-3, weight decay 1e-4, no label smoothing, at most 50
  epochs with early stopping on validation macro-F1.
* Tuning uses only the validation subset: 12 candidate configurations, each
  trained with three seeds (42,43,44); validation probabilities are averaged
  before computing the selection metric.  The official test subset is never
  touched during search or model selection.
* The baseline and the selected configuration are retrained with five seeds
  (42..46).  We report single-model mean/std and the soft-voting ensemble.
* A TF-IDF + logistic-regression model is included as an additional classical
  reference, not as the required deep-learning method.
"""

from __future__ import annotations

import json
import re
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from common import (
    BBC_LABELS,
    BBC_NAMES_ZH,
    COLORS,
    PROCESSED,
    RESULTS,
    SEED,
    configure_plotting,
    environment_info,
    save_figure,
    set_seed,
    write_json,
)
from textcnn_utils import (
    build_vocab,
    encode_texts,
    predict_textcnn,
    save_checkpoint,
    tokenize,
    train_textcnn,
)


warnings.filterwarnings("ignore", category=FutureWarning)
OUT = RESULTS / "bonus_bbc"
FIGS = OUT / "figures"
SEARCH_SEEDS = [42, 43, 44]
FINAL_SEEDS = [42, 43, 44, 45, 46]

BASE_CONFIG = {
    "embedding_dim": 128,
    "num_filters": 100,
    "kernel_sizes": [3, 4, 5],
    "dropout": 0.5,
    "lr": 0.001,
    "weight_decay": 0.0001,
    "label_smoothing": 0.0,
    "batch_size": 32,
    "epochs": 50,
    "patience": 8,
    "max_len": 512,
    "max_vocab": 20000,
    "min_freq": 2,
}

# Validation-guided search.  Each line is a pre-specified candidate; the
# baseline is included so that no test information is needed for comparison.
SEARCH_SPECS: OrderedDict[str, dict] = OrderedDict(
    [
        ("B00_baseline", {}),
        (
            "C01_regularized",
            {
                "num_filters": 64,
                "kernel_sizes": [2, 3, 4, 5],
                "dropout": 0.5,
                "lr": 0.0005,
                "weight_decay": 0.001,
                "label_smoothing": 0.05,
            },
        ),
        ("C02_dropout060", {"num_filters": 64, "kernel_sizes": [2, 3, 4, 5], "dropout": 0.6, "lr": 0.0005, "weight_decay": 0.001, "label_smoothing": 0.05}),
        ("C03_filters100", {"num_filters": 100, "kernel_sizes": [2, 3, 4, 5], "dropout": 0.5, "lr": 0.0005, "weight_decay": 0.001, "label_smoothing": 0.05}),
        ("C04_filters128", {"num_filters": 128, "kernel_sizes": [2, 3, 4, 5], "dropout": 0.5, "lr": 0.0005, "weight_decay": 0.001, "label_smoothing": 0.05}),
        ("C05_kernels345", {"num_filters": 64, "kernel_sizes": [3, 4, 5], "dropout": 0.5, "lr": 0.0005, "weight_decay": 0.001, "label_smoothing": 0.05}),
        ("C06_weight_decay1e4", {"num_filters": 64, "kernel_sizes": [2, 3, 4, 5], "dropout": 0.5, "lr": 0.0005, "weight_decay": 0.0001, "label_smoothing": 0.05}),
        ("C07_no_label_smoothing", {"num_filters": 64, "kernel_sizes": [2, 3, 4, 5], "dropout": 0.5, "lr": 0.0005, "weight_decay": 0.001, "label_smoothing": 0.0}),
        ("C08_lr1e3", {"num_filters": 64, "kernel_sizes": [2, 3, 4, 5], "dropout": 0.5, "lr": 0.001, "weight_decay": 0.001, "label_smoothing": 0.05}),
        ("C09_dropout040", {"num_filters": 64, "kernel_sizes": [2, 3, 4, 5], "dropout": 0.4, "lr": 0.0005, "weight_decay": 0.001, "label_smoothing": 0.05}),
        ("C10_embedding256", {"embedding_dim": 256, "num_filters": 64, "kernel_sizes": [2, 3, 4, 5], "dropout": 0.5, "lr": 0.0005, "weight_decay": 0.001, "label_smoothing": 0.05}),
        ("C11_label_smoothing010", {"num_filters": 64, "kernel_sizes": [2, 3, 4, 5], "dropout": 0.5, "lr": 0.0005, "weight_decay": 0.001, "label_smoothing": 0.1}),
    ]
)

ZH_SHORT = ["商业", "娱乐", "政治", "体育", "科技"]


def config_row(cfg: dict) -> dict:
    return {
        "embedding_dim": int(cfg["embedding_dim"]),
        "num_filters": int(cfg["num_filters"]),
        "kernel_sizes": "-".join(str(k) for k in cfg["kernel_sizes"]),
        "dropout": float(cfg["dropout"]),
        "lr": float(cfg["lr"]),
        "weight_decay": float(cfg["weight_decay"]),
        "label_smoothing": float(cfg["label_smoothing"]),
        "epochs": int(cfg["epochs"]),
        "patience": int(cfg["patience"]),
        "max_len": int(cfg["max_len"]),
    }


def classification_metrics(y_true: np.ndarray, pred: np.ndarray, probs=None) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, pred, labels=list(range(5)), average="macro", zero_division=0
    )
    _, _, wf1, _ = precision_recall_fscore_support(
        y_true, pred, labels=list(range(5)), average="weighted", zero_division=0
    )
    result = {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        "f1_weighted": wf1,
    }
    if probs is not None:
        result["roc_auc_ovr_macro"] = roc_auc_score(
            y_true, probs, multi_class="ovr", average="macro", labels=list(range(5))
        )
        result["log_loss"] = log_loss(y_true, probs, labels=list(range(5)))
    else:
        result["roc_auc_ovr_macro"] = np.nan
        result["log_loss"] = np.nan
    return result


def report_frame(y_true: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    rows = []
    p, r, f1, support = precision_recall_fscore_support(
        y_true, pred, labels=list(range(5)), average=None, zero_division=0
    )
    for i, name in enumerate(BBC_LABELS):
        rows.append(
            {
                "class": name,
                "class_zh": BBC_NAMES_ZH[name],
                "precision": p[i],
                "recall": r[i],
                "f1_score": f1[i],
                "support": int(support[i]),
            }
        )
    for average, name in [("macro", "macro avg"), ("weighted", "weighted avg")]:
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, pred, labels=list(range(5)), average=average, zero_division=0
        )
        rows.append(
            {
                "class": name,
                "class_zh": name,
                "precision": p,
                "recall": r,
                "f1_score": f1,
                "support": int(len(y_true)),
            }
        )
    rows.append(
        {
            "class": "accuracy",
            "class_zh": "准确率",
            "precision": np.nan,
            "recall": np.nan,
            "f1_score": accuracy_score(y_true, pred),
            "support": int(len(y_true)),
        }
    )
    return pd.DataFrame(rows)


def plot_confusion(y_true: np.ndarray, pred: np.ndarray, title: str, path: Path, key: str) -> None:
    raw = confusion_matrix(y_true, pred, labels=list(range(5)))
    normalized = confusion_matrix(y_true, pred, labels=list(range(5)), normalize="true")
    pd.DataFrame(raw, index=BBC_LABELS, columns=BBC_LABELS).to_csv(
        OUT / f"confusion_matrix_{key}.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(normalized, index=BBC_LABELS, columns=BBC_LABELS).to_csv(
        OUT / f"confusion_matrix_{key}_normalized.csv", encoding="utf-8-sig"
    )
    fig, ax = plt.subplots(figsize=(5.9, 4.9))
    sns.heatmap(
        normalized,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.6,
        linecolor="white",
        xticklabels=ZH_SHORT,
        yticklabels=ZH_SHORT,
        cbar_kws={"label": "按真实类别归一化比例", "shrink": 0.83},
        ax=ax,
    )
    ax.set_title(title, pad=10)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    fig.tight_layout()
    save_figure(fig, path)


def plot_confusion_pair(y_base, base_pred, y_opt, opt_pred) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.55))
    for ax, y, pred, title in [
        (axes[0], y_base, base_pred, "(a) TextCNN 基线集成"),
        (axes[1], y_opt, opt_pred, "(b) TextCNN 优化集成"),
    ]:
        normalized = confusion_matrix(y, pred, labels=list(range(5)), normalize="true")
        sns.heatmap(
            normalized,
            annot=True,
            fmt=".3f",
            cmap="Blues",
            vmin=0,
            vmax=1,
            square=True,
            linewidths=0.5,
            linecolor="white",
            xticklabels=ZH_SHORT,
            yticklabels=ZH_SHORT,
            cbar=False,
            ax=ax,
        )
        ax.set_title(title, pad=9)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
    fig.suptitle("BBC 测试集：归一化混淆矩阵对比", y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, FIGS / "fig_b04_bbc_confusion_comparison.png")


def plot_search(search: pd.DataFrame, selected_id: str) -> None:
    df = search.sort_values("val_f1_ensemble", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    colors = []
    for cid in df.candidate_id:
        if cid == selected_id:
            colors.append(COLORS["green"])
        elif cid == "B00_baseline":
            colors.append(COLORS["orange"])
        else:
            colors.append("#91B8D9")
    bars = ax.barh(np.arange(len(df)), df.val_f1_ensemble, color=colors, height=0.68)
    for bar, value in zip(bars, df.val_f1_ensemble):
        ax.annotate(f"{value:.4f}", (value, bar.get_y() + bar.get_height() / 2), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.4)
    ax.set_yticks(np.arange(len(df)), df.candidate_id)
    ax.set_xlim(max(0.90, df.val_f1_ensemble.min() - 0.01), df.val_f1_ensemble.max() + 0.007)
    ax.set_xlabel("验证集宏平均 F1（3 种子软投票集成）")
    ax.set_title("TextCNN 超参数候选的验证集表现")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor=COLORS["orange"], label="默认基线"),
            Patch(facecolor=COLORS["green"], label="验证集选中配置"),
            Patch(facecolor="#91B8D9", label="其他候选"),
        ],
        loc="lower right",
    )
    fig.tight_layout()
    save_figure(fig, FIGS / "fig_b06_textcnn_search.png")


def train_curves_plot(model_label: str, hist_summary: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.1, 4.15))
    x = hist_summary.epoch
    ax = axes[0]
    for metric, color, label in [
        ("train_loss", COLORS["blue"], "训练损失"),
        ("val_loss", COLORS["orange"], "验证损失"),
    ]:
        mean = hist_summary[f"{metric}_mean"]
        std = hist_summary[f"{metric}_std"].fillna(0)
        ax.plot(x, mean, color=color, lw=1.9, label=label)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.14, linewidth=0)
    ax.set_xlabel("训练轮次（epoch）")
    ax.set_ylabel("交叉熵损失")
    ax.set_title("损失曲线")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend()
    ax = axes[1]
    for metric, color, label in [
        ("train_accuracy", COLORS["blue"], "训练准确率"),
        ("val_accuracy", COLORS["orange"], "验证准确率"),
    ]:
        mean = hist_summary[f"{metric}_mean"]
        std = hist_summary[f"{metric}_std"].fillna(0)
        ax.plot(x, mean, color=color, lw=1.9, label=label)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.14, linewidth=0)
    ax.set_xlabel("训练轮次（epoch）")
    ax.set_ylabel("准确率")
    ax.set_title("准确率曲线")
    ax.set_ylim(0.25, 1.03)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    label_zh = {"baseline": "默认基线", "optimized": "优化配置"}.get(model_label, model_label)
    fig.suptitle(f"BBC TextCNN {label_zh}：5 个随机种子的训练曲线（均值 ± 标准差）", y=1.015, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, path)


def validation_comparison_plot(base_hist: pd.DataFrame, opt_hist: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    for hist, color, label in [
        (base_hist, COLORS["orange"], "TextCNN 基线"),
        (opt_hist, COLORS["green"], "TextCNN 优化"),
    ]:
        mean = hist["val_macro_f1_mean"]
        std = hist["val_macro_f1_std"].fillna(0)
        ax.plot(hist.epoch, mean, color=color, lw=2, label=label)
        ax.fill_between(hist.epoch, mean - std, mean + std, color=color, alpha=0.14, linewidth=0)
    ax.set_xlabel("训练轮次（epoch）")
    ax.set_ylabel("验证集宏平均 F1")
    ax.set_title("默认基线与优化配置的验证集宏 F1 曲线（5 种子均值 ± 标准差）")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save_figure(fig, FIGS / "fig_b05_bbc_validation_comparison.png")


def load_and_encode():
    data_dir = PROCESSED / "bbc"
    dfs = {
        name: pd.read_csv(data_dir / f"{name}.csv")
        for name in ["train", "val", "test"]
    }
    splits = pd.read_csv(data_dir / "splits.csv")
    train_texts = dfs["train"]["text"].tolist()
    vocab, counts, covered = build_vocab(
        train_texts,
        max_vocab=BASE_CONFIG["max_vocab"],
        min_freq=BASE_CONFIG["min_freq"],
    )
    (OUT / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=0), encoding="utf-8"
    )
    total_train_tokens = int(sum(counts.values()))
    token_stats = {}
    X, y = {}, {}
    for name, df in dfs.items():
        texts = df["text"].tolist()
        tok_lengths = np.array([len(tokenize(t)) for t in texts])
        tokens = [token for text in texts for token in tokenize(text)]
        unk = sum(1 for token in tokens if token not in vocab)
        token_stats[name] = {
            "n": len(df),
            "tokens_mean": round(float(tok_lengths.mean()), 2),
            "tokens_median": float(np.median(tok_lengths)),
            "tokens_p90": float(np.quantile(tok_lengths, 0.90)),
            "tokens_max": int(tok_lengths.max()),
            "truncated_fraction": round(float((tok_lengths > BASE_CONFIG["max_len"]).mean()), 4),
            "unk_rate": round(float(unk / max(len(tokens), 1)), 4),
        }
        X[name], lengths = encode_texts(texts, vocab, BASE_CONFIG["max_len"])
        y[name] = df["label_id"].to_numpy(dtype=int)

    preprocessing = {
        "tokenizer_regex": r"[a-z]+(?:'[a-z]+)? applied to lower-cased text",
        "vocab_size": int(len(vocab)),
        "special_tokens": {"<pad>": 0, "<unk>": 1},
        "min_freq": int(BASE_CONFIG["min_freq"]),
        "max_vocab": int(BASE_CONFIG["max_vocab"]),
        "train_unique_tokens": int(len(counts)),
        "train_tokens_total": total_train_tokens,
        "train_token_coverage": round(float(covered / max(total_train_tokens, 1)), 6),
        "max_len": int(BASE_CONFIG["max_len"]),
        "vocab_fit_on": "training split only",
        "split_token_stats": token_stats,
        "padding": "post-padding with id 0; pooling masks positions whose convolution window is not fully inside the real tokens",
    }
    write_json(OUT / "preprocessing_report.json", preprocessing)
    return dfs, splits, vocab, preprocessing, X, y


def run_search(X, y) -> tuple[pd.DataFrame, str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for candidate_id, overrides in SEARCH_SPECS.items():
        cfg = {**BASE_CONFIG, **overrides}
        t0 = time.time()
        val_probs = []
        val_f1s = []
        best_epochs = []
        epochs_trained = []
        for seed in SEARCH_SEEDS:
            result = train_textcnn(
                X["train"],
                y["train"],
                X["val"],
                y["val"],
                len(build_vocab_cache["vocab"]),
                cfg,
                seed,
                device,
                verbose=False,
            )
            val_out = predict_textcnn(result["model"], X["val"], y["val"], cfg, device)
            val_probs.append(val_out["probabilities"])
            val_f1s.append(float(result["best_val_macro_f1"]))
            best_epochs.append(int(result["best_epoch"]))
            epochs_trained.append(int(len(result["history"])))
            del result
            torch.cuda.empty_cache()
        mean_probs = np.mean(val_probs, axis=0)
        pred = mean_probs.argmax(axis=1)
        val_metrics = classification_metrics(y["val"], pred, mean_probs)
        row = {
            "candidate_id": candidate_id,
            "is_baseline": candidate_id == "B00_baseline",
            **config_row(cfg),
            "val_f1_ensemble": val_metrics["f1_macro"],
            "val_accuracy_ensemble": val_metrics["accuracy"],
            "val_logloss_ensemble": val_metrics["log_loss"],
            "val_f1_single_mean": float(np.mean(val_f1s)),
            "val_f1_single_std": float(np.std(val_f1s)),
            "best_epoch_mean": float(np.mean(best_epochs)),
            "epochs_trained_mean": float(np.mean(epochs_trained)),
            "seeds": "42,43,44",
            "elapsed_seconds": time.time() - t0,
        }
        rows.append(row)
        print(
            f"[BBC search] {candidate_id:25s} valF1(ens)={row['val_f1_ensemble']:.4f} "
            f"valAcc={row['val_accuracy_ensemble']:.4f} valLL={row['val_logloss_ensemble']:.4f} "
            f"singleF1={row['val_f1_single_mean']:.4f}±{row['val_f1_single_std']:.4f} "
            f"bestEpoch={row['best_epoch_mean']:.1f} time={row['elapsed_seconds']:.0f}s",
            flush=True,
        )

    search = pd.DataFrame(rows)
    search["_neg_logloss"] = -search["val_logloss_ensemble"]
    search = search.sort_values(
        ["val_f1_ensemble", "_neg_logloss"], ascending=[False, False], kind="mergesort"
    ).drop(columns="_neg_logloss").reset_index(drop=True)
    search.insert(0, "rank", np.arange(1, len(search) + 1))
    search.to_csv(OUT / "search_results.csv", index=False, encoding="utf-8-sig")
    selected = search.iloc[0]
    selected_id = str(selected["candidate_id"])
    selection = {
        "selection_metric": "validation macro-F1 of the 3-seed soft-voting ensemble",
        "tie_break": "lower validation log-loss",
        "search_seeds": SEARCH_SEEDS,
        "test_used_for_selection": False,
        "candidate_count": int(len(search)),
        "selected_candidate": selected_id,
        "selected_val_f1": float(selected["val_f1_ensemble"]),
        "selected_val_accuracy": float(selected["val_accuracy_ensemble"]),
        "selected_val_logloss": float(selected["val_logloss_ensemble"]),
        "selected_config": {**BASE_CONFIG, **SEARCH_SPECS[selected_id]},
    }
    write_json(OUT / "selection.json", selection)
    return search, selected_id


def final_evaluate(name: str, config: dict, X, y, dfs, device) -> dict:
    histories = []
    seed_rows = []
    val_probs = []
    test_probs = []
    for seed in FINAL_SEEDS:
        t0 = time.time()
        result = train_textcnn(
            X["train"],
            y["train"],
            X["val"],
            y["val"],
            int(config["vocab_size"]),
            config,
            seed,
            device,
            verbose=False,
        )
        val_out = predict_textcnn(result["model"], X["val"], y["val"], config, device)
        test_out = predict_textcnn(result["model"], X["test"], y["test"], config, device)
        val_metrics = classification_metrics(y["val"], val_out["pred"], val_out["probabilities"])
        test_metrics = classification_metrics(y["test"], test_out["pred"], test_out["probabilities"])
        val_probs.append(val_out["probabilities"])
        test_probs.append(test_out["probabilities"])
        seed_rows.append(
            {
                "model": name,
                "seed": seed,
                "best_epoch": int(result["best_epoch"]),
                "epochs_trained": int(len(result["history"])),
                "train_seconds": float(result["elapsed_seconds"]),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["f1_macro"],
                "val_loss": val_metrics["log_loss"],
                "test_accuracy": test_metrics["accuracy"],
                "test_balanced_accuracy": test_metrics["balanced_accuracy"],
                "test_macro_f1": test_metrics["f1_macro"],
                "test_roc_auc": test_metrics["roc_auc_ovr_macro"],
                "test_log_loss": test_metrics["log_loss"],
                "elapsed_seconds": time.time() - t0,
            }
        )
        hist = pd.DataFrame(result["history"])
        hist.insert(0, "seed", seed)
        histories.append(hist)
        if seed == 42:
            save_checkpoint(
                OUT / f"textcnn_{name}_seed42.pt",
                result["state_dict"],
                config,
                int(config["vocab_size"]),
                seed,
                int(result["best_epoch"]),
            )
            print(f"[BBC final] saved checkpoint for {name} seed=42", flush=True)
        del result
        torch.cuda.empty_cache()

    hist_all = pd.concat(histories, ignore_index=True)
    hist_all.to_csv(OUT / f"history_{name}_all_seeds.csv", index=False, encoding="utf-8-sig")
    metrics_cols = [
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "val_balanced_accuracy",
        "val_macro_f1",
    ]
    summary = (
        hist_all.groupby("epoch")[metrics_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["epoch"] + [f"{metric}_{stat}" for metric, stat in summary.columns[1:]]
    summary.to_csv(OUT / f"history_{name}_mean_std.csv", index=False, encoding="utf-8-sig")

    val_ens_probs = np.mean(val_probs, axis=0)
    test_ens_probs = np.mean(test_probs, axis=0)
    val_pred = val_ens_probs.argmax(axis=1)
    test_pred = test_ens_probs.argmax(axis=1)
    val_metrics = classification_metrics(y["val"], val_pred, val_ens_probs)
    test_metrics = classification_metrics(y["test"], test_pred, test_ens_probs)
    report = report_frame(y["test"], test_pred)
    report.to_csv(OUT / f"classification_report_{name}_ensemble.csv", index=False, encoding="utf-8-sig")
    (OUT / f"classification_report_{name}_ensemble.txt").write_text(
        classification_report(
            y["test"],
            test_pred,
            labels=list(range(5)),
            target_names=BBC_LABELS,
            digits=4,
            zero_division=0,
        ),
        encoding="utf-8",
    )
    test_df = dfs["test"]
    pred_table = pd.DataFrame(
        {
            "doc_id": test_df["doc_id"],
            "true_label": test_df["category"],
            "predicted_label": [BBC_LABELS[i] for i in test_pred],
            "confidence": test_ens_probs.max(axis=1),
        }
    )
    for i, label in enumerate(BBC_LABELS):
        pred_table[f"p_{label}"] = test_ens_probs[:, i]
    pred_table.to_csv(OUT / f"test_predictions_{name}_ensemble.csv", index=False, encoding="utf-8-sig")
    val_pred_table = pd.DataFrame(
        {
            "doc_id": dfs["val"]["doc_id"],
            "true_label": dfs["val"]["category"],
            "predicted_label": [BBC_LABELS[i] for i in val_pred],
            "confidence": val_ens_probs.max(axis=1),
        }
    )
    val_pred_table.to_csv(OUT / f"val_predictions_{name}_ensemble.csv", index=False, encoding="utf-8-sig")
    np.save(OUT / f"val_probabilities_{name}_ensemble.npy", val_ens_probs)
    np.save(OUT / f"test_probabilities_{name}_ensemble.npy", test_ens_probs)
    plot_confusion(
        y["test"],
        test_pred,
        f"BBC 测试集：TextCNN {name} 集成",
        FIGS / f"confusion_{name}_ensemble.png",
        f"{name}_ensemble",
    )
    train_curves_plot(name, summary, FIGS / f"fig_b02_training_curves_{name}.png")
    seed_df = pd.DataFrame(seed_rows)
    result = {
        "model": name,
        "config": {k: (v if k != "vocab_size" else int(v)) for k, v in config.items()},
        "seeds": FINAL_SEEDS,
        "ensemble_metric": "soft voting (mean predicted class probabilities)",
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "seed_metrics": seed_rows,
        "classification_report_test": report.to_dict(orient="records"),
        "checkpoint_seed42": f"textcnn_{name}_seed42.pt",
    }
    write_json(OUT / f"evaluation_{name}.json", result)
    print(f"[BBC final] {name} ensemble val={val_metrics['f1_macro']:.4f} test acc={test_metrics['accuracy']:.4f} testF1={test_metrics['f1_macro']:.4f}", flush=True)
    return {
        "evaluation": result,
        "history": hist_all,
        "history_summary": summary,
        "seed_df": seed_df,
        "test_pred": test_pred,
        "test_probs": test_ens_probs,
        "val_pred": val_pred,
    }


def run_tfidf_reference(dfs, X, y) -> dict:
    print("[BBC] classical reference: TF-IDF + logistic regression", flush=True)
    c_values = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    rows = []
    best = None
    for c in c_values:
        model = LogisticRegression(C=c, max_iter=3000, random_state=SEED)
        vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_features=40000,
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b",
        )
        xtr = vectorizer.fit_transform(dfs["train"]["text"])
        xva = vectorizer.transform(dfs["val"]["text"])
        model.fit(xtr, y["train"])
        pv = model.predict(xva)
        vm = classification_metrics(y["val"], pv)
        rows.append({"C": c, "val_accuracy": vm["accuracy"], "val_macro_f1": vm["f1_macro"], "val_log_loss": np.nan})
        if best is None or vm["f1_macro"] > best[0]:
            best = (vm["f1_macro"], c, vectorizer, model, vm)
    search = pd.DataFrame(rows).sort_values(["val_macro_f1", "C"], ascending=[False, True])
    search.to_csv(OUT / "reference_tfidf_search.csv", index=False, encoding="utf-8-sig")
    _, best_c, vectorizer, model, val_metrics = best
    xt = vectorizer.transform(dfs["test"]["text"])
    pt = model.predict(xt)
    prob = model.predict_proba(xt)
    test_metrics = classification_metrics(y["test"], pt, prob)
    result = {
        "model": "TF-IDF (word 1-2 grams, min_df=2, 40000 features) + LogisticRegression",
        "C": best_c,
        "vectorizer_vocab_size": int(len(vectorizer.vocabulary_)),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "note": "classical reference only, not the required deep-learning method; trained on the training subset, C selected on validation",
    }
    write_json(OUT / "reference_tfidf_metrics.json", result)
    table = pd.DataFrame(
        {
            "doc_id": dfs["test"]["doc_id"],
            "true_label": dfs["test"]["category"],
            "predicted_label": [BBC_LABELS[i] for i in pt],
            "confidence": prob.max(axis=1),
        }
    )
    table.to_csv(OUT / "test_predictions_tfidf_reference.csv", index=False, encoding="utf-8-sig")
    print("[BBC] TF-IDF reference test acc/F1", round(test_metrics["accuracy"], 4), round(test_metrics["f1_macro"], 4), flush=True)
    return result


def comparison_plot(tfidf: dict, base: dict, opt: dict) -> None:
    rows = [
        ("TF-IDF+LR\n（参照）", tfidf["test_metrics"]["accuracy"], tfidf["test_metrics"]["f1_macro"], COLORS["gray"]),
        ("TextCNN\n基线集成", base["evaluation"]["test_metrics"]["accuracy"], base["evaluation"]["test_metrics"]["f1_macro"], COLORS["orange"]),
        ("TextCNN\n优化集成", opt["evaluation"]["test_metrics"]["accuracy"], opt["evaluation"]["test_metrics"]["f1_macro"], COLORS["green"]),
    ]
    x = np.arange(len(rows))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    b1 = ax.bar(x - width / 2, [r[1] for r in rows], width, color=[r[3] for r in rows], alpha=0.92, label="准确率")
    b2 = ax.bar(x + width / 2, [r[2] for r in rows], width, color=[r[3] for r in rows], alpha=0.55, hatch="//", edgecolor="white", label="宏平均 F1")
    for bars in [b1, b2]:
        for bar in bars:
            ax.annotate(f"{bar.get_height():.4f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8, va="bottom")
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylim(0.9, 1.005)
    ax.set_ylabel("测试集分数")
    ax.set_title("BBC 测试集：线性参照与 TextCNN 基线/优化模型")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    save_figure(fig, FIGS / "fig_b07_bbc_model_comparison.png")


def error_analysis(opt: dict, dfs) -> None:
    test_df = dfs["test"].reset_index(drop=True)
    pred = pd.DataFrame(
        {
            "doc_id": test_df["doc_id"],
            "true_label": test_df["category"],
            "predicted_label": [BBC_LABELS[i] for i in opt["test_pred"]],
            "confidence": opt["test_probs"].max(axis=1),
        }
    )
    wrong = pred[pred.true_label != pred.predicted_label].copy()
    wrong["headline"] = [
        test_df.loc[i, "text"].split("\n", 1)[0][:220] for i in wrong.index
    ]
    wrong = wrong.sort_values("confidence", ascending=False)
    wrong.to_csv(OUT / "misclassified_optimized.csv", index=False, encoding="utf-8-sig")
    summary = wrong.groupby(["true_label", "predicted_label"]).size().reset_index(name="count")
    summary.sort_values("count", ascending=False).to_csv(
        OUT / "misclassified_pairs_optimized.csv", index=False, encoding="utf-8-sig"
    )
    print("[BBC] misclassified count", len(wrong), "top pairs:", summary.sort_values("count", ascending=False).head(5).to_dict("records"), flush=True)


def main() -> None:
    started = time.time()
    set_seed(SEED)
    configure_plotting()
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[BBC] device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
    dfs, splits, vocab, preprocessing, X, y = load_and_encode()
    # The vocabulary dictionary is shared read-only with the search routine.
    global build_vocab_cache
    build_vocab_cache = {"vocab": vocab}
    print("[BBC] vocab", len(vocab), "token stats", preprocessing["split_token_stats"], flush=True)
    write_json(OUT / "run_metadata.json", {"environment": environment_info(), "protocol": {
        "split": "hash-grouped stratified 70/15/15: 1558/333/334",
        "test_used_for_selection": False,
        "search_metric": "validation macro-F1 of 3-seed ensemble",
        "final_seeds": FINAL_SEEDS,
        "early_stopping": "validation macro-F1, patience=8, maximum 50 epochs",
    }, "baseline_config": BASE_CONFIG})

    search, selected_id = run_search(X, y)
    print("[BBC] selected by validation:", selected_id, flush=True)
    selected_config = {**BASE_CONFIG, **SEARCH_SPECS[selected_id]}
    selected_config["vocab_size"] = len(vocab)
    base_config = {**BASE_CONFIG, "vocab_size": len(vocab)}

    baseline = final_evaluate("baseline", base_config, X, y, dfs, device)
    optimized = final_evaluate("optimized", selected_config, X, y, dfs, device)
    tfidf = run_tfidf_reference(dfs, X, y)
    error_analysis(optimized, dfs)
    plot_confusion_pair(y["test"], baseline["test_pred"], y["test"], optimized["test_pred"])
    validation_comparison_plot(baseline["history_summary"], optimized["history_summary"])
    plot_search(search, selected_id)
    comparison_plot(tfidf, baseline, optimized)

    per_seed = pd.concat([baseline["seed_df"], optimized["seed_df"]], ignore_index=True)
    per_seed.to_csv(OUT / "per_seed_metrics.csv", index=False, encoding="utf-8-sig")
    seed_summary = per_seed.groupby("model").agg(
        seeds=("seed", "count"),
        accuracy_mean=("test_accuracy", "mean"),
        accuracy_std=("test_accuracy", "std"),
        macro_f1_mean=("test_macro_f1", "mean"),
        macro_f1_std=("test_macro_f1", "std"),
        val_macro_f1_mean=("val_macro_f1", "mean"),
        val_macro_f1_std=("val_macro_f1", "std"),
    ).reset_index()
    seed_summary.to_csv(OUT / "seed_robustness_summary.csv", index=False, encoding="utf-8-sig")

    final_rows = []
    for label, obj in [("TextCNN baseline ensemble", baseline), ("TextCNN optimized ensemble", optimized)]:
        row = {"model": label, "kind": "deep_ensemble", **obj["evaluation"]["test_metrics"]}
        final_rows.append(row)
    final_rows.append({"model": "TF-IDF + LogisticRegression reference", "kind": "classical_reference", **tfidf["test_metrics"]})
    pd.DataFrame(final_rows).to_csv(OUT / "final_test_metrics.csv", index=False, encoding="utf-8-sig")

    summary = {
        "environment": environment_info(),
        "dataset": "BBC News full text (2225 documents, 5 categories)",
        "split": {"train": len(dfs["train"]), "val": len(dfs["val"]), "test": len(dfs["test"]), "grouped_by_text_sha256": True},
        "preprocessing": preprocessing,
        "baseline_config": base_config,
        "selected_candidate": selected_id,
        "selected_config": selected_config,
        "search_metric": "validation macro-F1 of 3-seed ensemble; test untouched",
        "search_results": search.to_dict(orient="records"),
        "baseline_ensemble": baseline["evaluation"],
        "optimized_ensemble": optimized["evaluation"],
        "seed_robustness": seed_summary.to_dict(orient="records"),
        "tfidf_reference": tfidf,
        "test_metric_comparison": final_rows,
        "selected_config_changes": SEARCH_SPECS[selected_id],
        "checkpoint_seed42": {"baseline": "textcnn_baseline_seed42.pt", "optimized": "textcnn_optimized_seed42.pt"},
        "elapsed_seconds": round(time.time() - started, 1),
    }
    write_json(OUT / "summary.json", summary)
    print("[BBC] finished in", round(time.time() - started, 1), "s", flush=True)
    print("[BBC] baseline test ensemble:", {k: round(v, 4) for k, v in baseline["evaluation"]["test_metrics"].items()}, flush=True)
    print("[BBC] optimized test ensemble:", {k: round(v, 4) for k, v in optimized["evaluation"]["test_metrics"].items()}, flush=True)
    print("[BBC] selected candidate:", selected_id, SEARCH_SPECS[selected_id], flush=True)


if __name__ == "__main__":
    main()
