"""Base task: ECG5000 multi-class classification with classical ML.

Outputs
-------
results/base_ecg/
    metrics_*.csv, classification_report_*, confusion matrices,
    learning curves, predictions, fitted best pipeline, tuning table,
    run_metadata.json and report-ready figures.

Protocol
--------
* Official UCR training/test split (500/4500).
* Model comparison uses out-of-fold (OOF) predictions from the same stratified
  5-fold split of the training subset; the test subset is never used to choose
  a model or a hyperparameter.
* Accuracy and class-balanced / macro metrics are both reported because the
  training counts range from 292 (N) to 2 (UB).
* Classical models have no epoch-wise loss.  Their training behaviour is shown
  with train-vs-validation accuracy learning curves.
"""

from __future__ import annotations

import itertools
import platform
import time
import warnings
from collections import OrderedDict

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    precision_recall_fscore_support,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    learning_curve,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import (
    COLORS,
    ECG_LABELS,
    ECG_NAMES,
    PROCESSED,
    RESULTS,
    SEED,
    configure_plotting,
    environment_info,
    save_figure,
    set_seed,
    write_json,
)


warnings.filterwarnings("ignore", message="The least populated class.*")
OUT = RESULTS / "base_ecg"
FIGS = OUT / "figures"
DISPLAY = OrderedDict(
    [
        ("logreg", "逻辑回归"),
        ("rbf_svm", "RBF-SVM"),
        ("random_forest", "随机森林"),
        ("knn", "KNN"),
    ]
)


def build_baselines() -> OrderedDict:
    return OrderedDict(
        [
            (
                "logreg",
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=1.0,
                        max_iter=5000,
                        solver="lbfgs",
                        class_weight="balanced",
                        random_state=SEED,
                    ),
                ),
            ),
            (
                "rbf_svm",
                make_pipeline(
                    StandardScaler(),
                    SVC(
                        C=1.0,
                        kernel="rbf",
                        gamma="scale",
                        class_weight="balanced",
                        decision_function_shape="ovr",
                        random_state=SEED,
                    ),
                ),
            ),
            (
                "random_forest",
                make_pipeline(
                    StandardScaler(),
                    RandomForestClassifier(
                        n_estimators=500,
                        max_features="sqrt",
                        min_samples_leaf=1,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ),
            (
                "knn",
                make_pipeline(
                    StandardScaler(),
                    KNeighborsClassifier(
                        n_neighbors=5,
                        weights="distance",
                        metric="minkowski",
                        p=2,
                        n_jobs=-1,
                    ),
                ),
            ),
        ]
    )


def score_output(model, X: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        return model.predict_proba(X), "predict_proba"
    except AttributeError:
        pass
    try:
        return model.decision_function(X), "decision_function"
    except AttributeError as exc:
        raise AttributeError("model exposes neither probability nor decision scores") from exc


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None = None,
    score_kind: str = "",
) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ECG_LABELS, average="macro", zero_division=0
    )
    wp, wr, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ECG_LABELS, average="weighted", zero_division=0
    )
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        "precision_weighted": wp,
        "recall_weighted": wr,
        "f1_weighted": wf1,
        "score_kind": score_kind,
    }
    if scores is not None:
        auc_scores = scores
        if score_kind == "decision_function":
            # sklearn's multiclass ROC-AUC expects row-wise probabilities.
            # A softmax is a monotone transform per class ranking, so it leaves
            # each one-vs-rest AUC unchanged while satisfying that API check.
            shifted = scores - scores.max(axis=1, keepdims=True)
            exponent = np.exp(shifted)
            auc_scores = exponent / exponent.sum(axis=1, keepdims=True)
            out["score_kind"] = "decision_function(softmax_for_AUC)"
        out["roc_auc_ovr_macro"] = roc_auc_score(
            y_true,
            auc_scores,
            multi_class="ovr",
            average="macro",
            labels=ECG_LABELS,
        )
    else:
        out["roc_auc_ovr_macro"] = np.nan
    return out


def report_frame(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    rows = []
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=ECG_LABELS, average=None, zero_division=0
    )
    for i, label in enumerate(ECG_LABELS):
        rows.append(
            {
                "class": ECG_NAMES[label],
                "precision": p[i],
                "recall": r[i],
                "f1_score": f1[i],
                "support": int(support[i]),
            }
        )
    for average, name in [("macro", "macro avg"), ("weighted", "weighted avg")]:
        p, r, f1, support = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=ECG_LABELS,
            average=average,
            zero_division=0,
        )
        rows.append(
            {
                "class": name,
                "precision": p,
                "recall": r,
                "f1_score": f1,
                "support": int(len(y_true)),
            }
        )
    rows.append(
        {
            "class": "accuracy",
            "precision": np.nan,
            "recall": np.nan,
            "f1_score": accuracy_score(y_true, y_pred),
            "support": int(len(y_true)),
        }
    )
    return pd.DataFrame(rows)


def plot_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    path,
    key: str,
) -> None:
    raw = confusion_matrix(y_true, y_pred, labels=ECG_LABELS)
    normalized = confusion_matrix(
        y_true, y_pred, labels=ECG_LABELS, normalize="true"
    )
    names = [ECG_NAMES[k] for k in ECG_LABELS]
    pd.DataFrame(raw, index=names, columns=names).to_csv(
        OUT / f"confusion_matrix_{key}.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(normalized, index=names, columns=names).to_csv(
        OUT / f"confusion_matrix_{key}_normalized.csv", encoding="utf-8-sig"
    )
    fig, ax = plt.subplots(figsize=(6.1, 5.0))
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
        xticklabels=names,
        yticklabels=names,
        cbar_kws={"label": "按真实类别归一化比例", "shrink": 0.82},
        ax=ax,
    )
    ax.set_title(title, pad=10)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    save_figure(fig, path)


def plot_overview(X_train, y_train, X_test, y_test) -> None:
    names = [ECG_NAMES[k] for k in ECG_LABELS]
    tr = [int((y_train == k).sum()) for k in ECG_LABELS]
    te = [int((y_test == k).sum()) for k in ECG_LABELS]
    pos = np.arange(len(names))
    width = 0.37
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    bars1 = ax.bar(pos - width / 2, tr, width, color=COLORS["blue"], label="训练集（500）")
    bars2 = ax.bar(pos + width / 2, te, width, color=COLORS["gold"], label="测试集（4500）")
    ax.set_yscale("log")
    ax.set_ylabel("样本数（对数刻度）")
    ax.set_xlabel("标注类别")
    ax.set_xticks(pos, names)
    ax.set_title("ECG5000 官方划分的类别分布")
    ax.grid(axis="y", which="both")
    ax.set_axisbelow(True)
    for bars, counts in [(bars1, tr), (bars2, te)]:
        for bar, count in zip(bars, counts):
            ax.annotate(
                str(count),
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.set_ylim(1, max(max(tr), max(te)) * 2.5)
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_figure(fig, FIGS / "fig01_ecg_class_distribution.png")

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 5.9), sharex=True)
    axes = axes.ravel()
    for ax, label in zip(axes, ECG_LABELS):
        Xc = X_train[y_train == label]
        mean = Xc.mean(axis=0)
        std = Xc.std(axis=0)
        t = np.arange(Xc.shape[1])
        color = plt.cm.tab10((label - 1) % 10)
        ax.plot(t, mean, color=color, lw=1.7)
        ax.fill_between(t, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
        ax.set_title(f"{ECG_NAMES[label]}（n={len(Xc)}）")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    axes[-1].axis("off")
    for ax in axes[[3, 4]]:
        ax.set_xlabel("时间步")
    for ax in axes[[0, 3]]:
        ax.set_ylabel("标准化幅值")
    fig.suptitle("训练集各类心电波形的均值与 ±1 标准差", y=1.01, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, FIGS / "fig02_ecg_class_waveforms.png")


def run_baselines(X_train, y_train, X_test, y_test, cv):
    models = build_baselines()
    trained = {}
    oof_rows = []
    test_rows = []
    oof_table = {"y_true": y_train}
    test_table = {"y_true": y_test}
    for key, model in models.items():
        print(f"[ECG] baseline {key} ({DISPLAY[key]})", flush=True)
        oof_pred = cross_val_predict(model, X_train, y_train, cv=cv, n_jobs=-1)
        oof_metrics = compute_metrics(y_train, oof_pred)
        oof_metrics.update({"model": key, "display": DISPLAY[key], "features": 140})
        oof_rows.append(oof_metrics)
        oof_table[f"{key}_pred"] = oof_pred

        model.fit(X_train, y_train)
        trained[key] = model
        y_pred = model.predict(X_test)
        scores, score_kind = score_output(model, X_test)
        test_metrics = compute_metrics(y_test, y_pred, scores, score_kind)
        test_metrics.update({"model": key, "display": DISPLAY[key], "features": 140})
        test_rows.append(test_metrics)
        test_table[f"{key}_pred"] = y_pred

        report = report_frame(y_test, y_pred)
        report.to_csv(OUT / f"classification_report_{key}.csv", index=False, encoding="utf-8-sig")
        report.round(4).to_csv(OUT / f"classification_report_{key}.txt", sep="\t", index=False)
        plot_confusion(
            y_test,
            y_pred,
            f"{DISPLAY[key]}：测试集混淆矩阵",
            FIGS / f"confusion_{key}.png",
            key,
        )

    oof_df = pd.DataFrame(oof_rows)
    test_df = pd.DataFrame(test_rows)
    oof_df.to_csv(OUT / "metrics_oof_baselines.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(OUT / "metrics_test_baselines.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(oof_table).to_csv(OUT / "oof_predictions_baselines.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(test_table).to_csv(OUT / "test_predictions_baselines.csv", index=False, encoding="utf-8-sig")
    return models, trained, oof_df, test_df


def run_learning_curves(X_train, y_train, cv):
    print("[ECG] learning curves", flush=True)
    rng = np.random.RandomState(SEED)
    order = rng.permutation(len(y_train))
    Xs, ys = X_train[order], y_train[order]
    train_sizes = np.array([0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0])
    curves = {}
    for key, model in build_baselines().items():
        sizes, train_scores, valid_scores = learning_curve(
            model,
            Xs,
            ys,
            train_sizes=train_sizes,
            cv=cv,
            scoring="accuracy",
            n_jobs=1,
            shuffle=False,
            error_score="raise",
        )
        df = pd.DataFrame(
            {
                "n_train_samples": sizes.astype(int),
                "train_accuracy_mean": train_scores.mean(axis=1),
                "train_accuracy_std": train_scores.std(axis=1),
                "cv_accuracy_mean": valid_scores.mean(axis=1),
                "cv_accuracy_std": valid_scores.std(axis=1),
            }
        )
        df.to_csv(OUT / f"learning_curve_{key}.csv", index=False, encoding="utf-8-sig")
        curves[key] = df

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.3))
    for ax, (key, df), letter in zip(axes.ravel(), curves.items(), "abcd"):
        x = df["n_train_samples"]
        ax.plot(x, df["train_accuracy_mean"], marker="o", ms=4.2, lw=1.8, color=COLORS["blue"], label="训练准确率")
        ax.fill_between(
            x,
            df["train_accuracy_mean"] - df["train_accuracy_std"],
            df["train_accuracy_mean"] + df["train_accuracy_std"],
            color=COLORS["blue"],
            alpha=0.13,
            linewidth=0,
        )
        ax.plot(x, df["cv_accuracy_mean"], marker="s", ms=4.2, lw=1.8, color=COLORS["orange"], label="5 折验证准确率")
        ax.fill_between(
            x,
            df["cv_accuracy_mean"] - df["cv_accuracy_std"],
            df["cv_accuracy_mean"] + df["cv_accuracy_std"],
            color=COLORS["orange"],
            alpha=0.15,
            linewidth=0,
        )
        ax.set_title(f"({letter}) {DISPLAY[key]}")
        ax.set_xlabel("训练样本数")
        ax.set_ylabel("准确率")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        lo = min(df["train_accuracy_mean"].min(), df["cv_accuracy_mean"].min()) - 0.06
        ax.set_ylim(max(0.45, lo), 1.035)
        ax.legend(loc="lower right", fontsize=9)
    fig.suptitle("ECG5000 经典模型学习曲线（带 ±1 标准差阴影）", y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, FIGS / "fig03_ecg_learning_curves.png")
    return curves


def run_kmeans(X_train, y_train, X_test, y_test):
    print("[ECG] unsupervised KMeans", flush=True)
    scaler = StandardScaler().fit(X_train)
    Xtr_s = scaler.transform(X_train)
    Xte_s = scaler.transform(X_test)
    kmeans = KMeans(n_clusters=5, n_init=20, random_state=SEED)
    cluster_train = kmeans.fit_predict(Xtr_s)
    cluster_test = kmeans.predict(Xte_s)

    # Rows are true labels, columns are cluster ids 0..4.
    cross = np.zeros((5, 5), dtype=int)
    for ti, true_label in enumerate(ECG_LABELS):
        for ci, cluster in enumerate(range(5)):
            cross[ti, ci] = int(((y_train == true_label) & (cluster_train == cluster)).sum())
    row_ind, col_ind = linear_sum_assignment(-cross)
    cluster_to_label = {int(c): ECG_LABELS[int(r)] for r, c in zip(row_ind, col_ind)}
    pred_test = np.array([cluster_to_label[int(c)] for c in cluster_test])
    pred_train = np.array([cluster_to_label[int(c)] for c in cluster_train])

    homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(y_test, cluster_test)
    metrics = {
        "method": "KMeans(k=5, all 140 standardized features)",
        "test_accuracy_after_hungarian_mapping": accuracy_score(y_test, pred_test),
        "test_balanced_accuracy_after_mapping": balanced_accuracy_score(y_test, pred_test),
        "test_macro_f1_after_mapping": f1_score(y_test, pred_test, labels=ECG_LABELS, average="macro", zero_division=0),
        "test_adjusted_rand_index": adjusted_rand_score(y_test, cluster_test),
        "test_normalized_mutual_info": normalized_mutual_info_score(y_test, cluster_test),
        "test_homogeneity": homogeneity,
        "test_completeness": completeness,
        "test_v_measure": v_measure,
        "test_silhouette_score": silhouette_score(
            Xte_s, cluster_test, sample_size=2000, random_state=SEED
        ),
        "silhouette_sample_size": 2000,
        "train_inertia": float(kmeans.inertia_),
        "cluster_to_label_mapping": {str(k): ECG_NAMES[v] for k, v in sorted(cluster_to_label.items())},
        "test_cluster_counts": {str(k): int((cluster_test == k).sum()) for k in range(5)},
        "test_true_counts": {ECG_NAMES[k]: int((y_test == k).sum()) for k in ECG_LABELS},
        "mapping_fit_on": "training subset only (Hungarian matching of cluster to label)",
    }
    pd.DataFrame([metrics]).drop(
        columns=["cluster_to_label_mapping", "test_cluster_counts", "test_true_counts"]
    ).to_csv(OUT / "metrics_unsupervised_kmeans.csv", index=False, encoding="utf-8-sig")
    report = report_frame(y_test, pred_test)
    report.to_csv(OUT / "classification_report_kmeans_mapped.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        {
            "y_true": y_test,
            "cluster": cluster_test,
            "mapped_label": pred_test,
        }
    ).to_csv(OUT / "test_predictions_kmeans.csv", index=False, encoding="utf-8-sig")
    joblib.dump({"scaler": scaler, "kmeans": kmeans, "cluster_to_label": cluster_to_label}, OUT / "kmeans_model.joblib", compress=3)

    pca2 = PCA(n_components=2, random_state=SEED).fit(Xtr_s)
    coords = pca2.transform(Xte_s)
    subset_idx, _ = train_test_split(
        np.arange(len(y_test)), train_size=1500, stratify=y_test, random_state=SEED
    )
    plot_df = pd.DataFrame(
        {
            "pc1": coords[subset_idx, 0],
            "pc2": coords[subset_idx, 1],
            "true_label": y_test[subset_idx],
            "kmeans_cluster": cluster_test[subset_idx],
        }
    )
    plot_df.to_csv(OUT / "kmeans_test_pca2d_scatter.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharex=True, sharey=True)
    for label in ECG_LABELS:
        part = plot_df[plot_df.true_label == label]
        axes[0].scatter(part.pc1, part.pc2, s=13, alpha=0.65, color=plt.cm.tab10(label - 1), label=ECG_NAMES[label])
    for c in range(5):
        part = plot_df[plot_df.kmeans_cluster == c]
        axes[1].scatter(part.pc1, part.pc2, s=13, alpha=0.65, color=plt.cm.tab10(c), label=f"簇 {c}")
    explained = pca2.explained_variance_ratio_ * 100
    for ax, title in zip(axes, ["(a) 真实类别", "(b) KMeans 聚类结果"]):
        ax.set_title(title)
        ax.set_xlabel(f"PC1（解释方差 {explained[0]:.1f}%）")
        ax.grid(alpha=0.35)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"PC2（解释方差 {explained[1]:.1f}%）")
    axes[0].legend(loc="upper right", ncol=2, fontsize=8, markerscale=1.4)
    axes[1].legend(loc="upper right", ncol=2, fontsize=8, markerscale=1.4)
    fig.suptitle("KMeans 在 ECG5000 测试集上的 PCA 二维投影（展示 1500 个分层抽样点）", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, FIGS / "fig06_ecg_kmeans_pca.png")
    return metrics


def tune_svm(X_train, y_train, cv):
    print("[ECG] tuning best baseline: StandardScaler -> PCA -> RBF-SVM", flush=True)
    grid_rows = []
    candidates = []
    # None denotes the original 140 features without PCA.
    for n_components, c_value, gamma, class_weight in itertools.product(
        [None, 10, 20, 30, 40, 60, 80, 100],
        [1.0, 2.0, 5.0, 10.0, 20.0, 50.0],
        ["scale", 0.001, 0.002, 0.005, 0.01],
        [None, "balanced"],
    ):
        steps = [StandardScaler()]
        if n_components is not None:
            steps.append(PCA(n_components=n_components, random_state=SEED))
        steps.append(
            SVC(
                C=c_value,
                kernel="rbf",
                gamma=gamma,
                class_weight=class_weight,
                decision_function_shape="ovr",
                random_state=SEED,
            )
        )
        model = make_pipeline(*steps)
        oof_pred = cross_val_predict(model, X_train, y_train, cv=cv, n_jobs=-1)
        p, r, f1, _ = precision_recall_fscore_support(
            y_train, oof_pred, labels=ECG_LABELS, average="macro", zero_division=0
        )
        row = {
            "pca_components": n_components if n_components is not None else 140,
            "pca_enabled": n_components is not None,
            "C": c_value,
            "gamma": str(gamma),
            "class_weight": "None" if class_weight is None else class_weight,
            "cv_accuracy": accuracy_score(y_train, oof_pred),
            "cv_balanced_accuracy": balanced_accuracy_score(y_train, oof_pred),
            "cv_precision_macro": p,
            "cv_recall_macro": r,
            "cv_f1_macro": f1,
        }
        grid_rows.append(row)
        candidates.append((row, model))
    tuning = pd.DataFrame(grid_rows)
    # Highest OOF macro-F1 wins.  On exact ties, prefer fewer retained features.
    tuning["_neg_features"] = -tuning["pca_components"]
    tuning = tuning.sort_values(
        ["cv_f1_macro", "_neg_features", "C"],
        ascending=[False, False, True],
        kind="mergesort",
    ).drop(columns="_neg_features").reset_index(drop=True)
    tuning.insert(0, "rank", np.arange(1, len(tuning) + 1))
    tuning.to_csv(OUT / "tuning_svm_pca_results.csv", index=False, encoding="utf-8-sig")
    best_row = tuning.iloc[0].to_dict()
    # Rebuild the model that corresponds to the top row.
    comp = None if not bool(best_row["pca_enabled"]) else int(best_row["pca_components"])
    gamma = best_row["gamma"]
    if gamma not in ("scale", "auto"):
        gamma = float(gamma)
    class_weight = None if best_row["class_weight"] == "None" else best_row["class_weight"]
    steps = [StandardScaler()]
    if comp is not None:
        steps.append(PCA(n_components=comp, random_state=SEED))
    steps.append(
        SVC(
            C=float(best_row["C"]),
            kernel="rbf",
            gamma=gamma,
            class_weight=class_weight,
            decision_function_shape="ovr",
            random_state=SEED,
        )
    )
    best_model = make_pipeline(*steps)
    best_config = {
        "model": "SVC",
        "kernel": "rbf",
        "pipeline": ["StandardScaler", "PCA" if comp is not None else "Identity", "SVC"],
        "pca_components": comp,
        "input_dim": 140,
        "effective_dim": comp if comp is not None else 140,
        "C": float(best_row["C"]),
        "gamma": gamma,
        "class_weight": class_weight,
        "cv_f1_macro": float(best_row["cv_f1_macro"]),
        "cv_accuracy": float(best_row["cv_accuracy"]),
        "selection": "maximum 5-fold OOF macro-F1 on the 500-sample training subset; test set untouched",
        "grid_size": int(len(tuning)),
    }
    write_json(OUT / "best_model_config.json", best_config)
    return best_model, best_config, tuning


def evaluate_optimized(best_model, best_config, X_train, y_train, X_test, y_test, cv, baseline_key):
    print("[ECG] evaluating optimized model", flush=True)
    # Refit the already tuned, already validated pipeline on all training data.
    best_model.fit(X_train, y_train)
    joblib.dump(best_model, OUT / "best_svm_pca_model.joblib", compress=3)
    pred = best_model.predict(X_test)
    scores, score_kind = score_output(best_model, X_test)
    metrics = compute_metrics(y_test, pred, scores, score_kind)
    metrics.update(
        {
            "model": "rbf_svm_pca_tuned",
            "display": "RBF-SVM（PCA+调参）",
            "features": best_config["effective_dim"],
        }
    )
    report = report_frame(y_test, pred)
    report.to_csv(OUT / "classification_report_rbf_svm_pca_tuned.csv", index=False, encoding="utf-8-sig")
    report.round(4).to_csv(OUT / "classification_report_rbf_svm_pca_tuned.txt", sep="\t", index=False)
    pd.DataFrame({"y_true": y_test, "y_pred": pred}).to_csv(OUT / "test_predictions_rbf_svm_pca_tuned.csv", index=False, encoding="utf-8-sig")
    np.save(OUT / "test_scores_rbf_svm_pca_tuned.npy", scores)
    plot_confusion(
        y_test,
        pred,
        "优化后的 RBF-SVM：测试集混淆矩阵",
        FIGS / "confusion_optimized.png",
        "optimized",
    )
    oof_pred = cross_val_predict(best_model, X_train, y_train, cv=cv, n_jobs=-1)
    oof = compute_metrics(y_train, oof_pred)
    oof.update({"model": "rbf_svm_pca_tuned", "display": "RBF-SVM（PCA+调参）", "features": best_config["effective_dim"]})
    pd.DataFrame({"y_true": y_train, "y_pred": oof_pred}).to_csv(OUT / "oof_predictions_rbf_svm_pca_tuned.csv", index=False, encoding="utf-8-sig")
    return metrics, oof, pred, report


def plot_model_comparison(test_df, oof_df) -> None:
    df = test_df.copy()
    keys = ["logreg", "rbf_svm", "random_forest", "knn", "rbf_svm_pca_tuned"]
    df = df.set_index("model").loc[keys].reset_index()
    labels = ["逻辑\n回归", "RBF-\nSVM", "随机\n森林", "KNN", "RBF-SVM\nPCA+调参"]
    x = np.arange(len(df))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.15))
    metrics = [
        ("accuracy", "测试集准确率", COLORS["blue"]),
        ("f1_macro", "测试集宏平均 F1", COLORS["orange"]),
    ]
    for ax, (metric, title, color) in zip(axes, metrics):
        bars = ax.bar(x, df[metric], width=0.58, color=[color if i < 4 else COLORS["green"] for i in range(len(df))], alpha=0.92)
        for bar, value in zip(bars, df[metric]):
            ax.annotate(
                f"{value:.3f}",
                (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.set_xticks(x, labels)
        ax.set_ylim(0, max(df[metric]) * 1.18)
        ax.set_title(title)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    fig.suptitle("ECG5000 测试集：四个基线模型与优化模型", y=1.02, fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, FIGS / "fig04_ecg_model_comparison.png")

    # OOF vs test for the optimized model, by class.
    fig, ax = plt.subplots(figsize=(8.2, 4.1))
    merged = oof_df.merge(
        test_df,
        on="model",
        suffixes=("_oof", "_test"),
    )
    roww = merged[merged.model == "rbf_svm_pca_tuned"].iloc[0]
    metrics2 = [("accuracy", "准确率"), ("balanced_accuracy", "平衡准确率"), ("precision_macro", "宏精确率"), ("recall_macro", "宏召回率"), ("f1_macro", "宏 F1")]
    xx = np.arange(len(metrics2))
    ax.bar(xx - 0.18, [roww[k + "_oof"] for k, _ in metrics2], width=0.35, label="5 折 OOF", color=COLORS["teal"])
    ax.bar(xx + 0.18, [roww[k + "_test"] for k, _ in metrics2], width=0.35, label="官方测试集", color=COLORS["navy"])
    for i, (k, _) in enumerate(metrics2):
        ax.annotate(f"{roww[k + '_oof']:.3f}", (i - 0.18, roww[k + "_oof"]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        ax.annotate(f"{roww[k + '_test']:.3f}", (i + 0.18, roww[k + "_test"]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(xx, [label for _, label in metrics2])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("分数")
    ax.set_title("优化模型：训练集 OOF 与官方测试集指标")
    ax.legend(loc="lower right")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, FIGS / "fig05_ecg_optimized_generalization.png")


def plot_tuning_curve(tuning: pd.DataFrame, best_config: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    grouped = tuning.groupby("pca_components", sort=True)["cv_f1_macro"].max().reset_index()
    x = np.arange(len(grouped))
    best_c = best_config["effective_dim"]
    colors = [COLORS["green"] if int(c) == int(best_c) else COLORS["blue"] for c in grouped.pca_components]
    bars = ax.bar(x, grouped.cv_f1_macro, color=colors, width=0.64, alpha=0.92)
    for bar, value in zip(bars, grouped.cv_f1_macro):
        ax.annotate(f"{value:.4f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x, [f"原始\n{int(c)}" if int(c) == 140 else f"PCA\n{int(c)}" for c in grouped.pca_components])
    ax.set_xlabel("输入表示与保留维数")
    ax.set_ylabel("最优 5 折 OOF 宏平均 F1")
    ax.set_ylim(0.60, max(grouped.cv_f1_macro) + 0.025)
    ax.set_title("特征降维与超参数联合搜索：各维数最优 OOF 宏 F1")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.annotate(
        f"选中 PCA-{best_config['effective_dim']}，C={best_config['C']:.0f}，\ngamma={best_config['gamma']}",
        xy=(list(grouped.pca_components).index(best_c), grouped.cv_f1_macro.max()),
        xytext=(10, -38),
        textcoords="offset points",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": COLORS["green"], "linewidth": 0.8},
        arrowprops={"arrowstyle": "->", "color": COLORS["green"], "lw": 1},
    )
    fig.tight_layout()
    save_figure(fig, FIGS / "fig07_ecg_pca_tuning.png")


def save_final_tables(base_oof, base_test, opt_metrics, opt_oof, best_key, baseline_name):
    oof_all = pd.concat([base_oof, pd.DataFrame([opt_oof])], ignore_index=True)
    test_all = pd.concat([base_test, pd.DataFrame([opt_metrics])], ignore_index=True)
    cols = [
        "model",
        "display",
        "features",
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "roc_auc_ovr_macro",
        "score_kind",
    ]
    for c in cols:
        if c not in oof_all:
            oof_all[c] = np.nan
        if c not in test_all:
            test_all[c] = np.nan
    # Keep the score_kind blank for training OOF rows, which have no AUC.
    oof_all.to_csv(OUT / "metrics_oof_all.csv", index=False, encoding="utf-8-sig")
    test_all[cols].to_csv(OUT / "metrics_test_all.csv", index=False, encoding="utf-8-sig")

    before = base_test.loc[base_test.model == best_key].iloc[0]
    after = pd.Series(opt_metrics)
    comparison_cols = [
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "roc_auc_ovr_macro",
    ]
    comp = pd.DataFrame(
        {
            "metric": comparison_cols,
            "baseline_svm": [before[c] for c in comparison_cols],
            "optimized_pca_svm": [after[c] for c in comparison_cols],
        }
    )
    comp["delta"] = comp.optimized_pca_svm - comp.baseline_svm
    comp.to_csv(OUT / "baseline_vs_optimized.csv", index=False, encoding="utf-8-sig")
    write_json(
        OUT / "baseline_vs_optimized.json",
        {
            "selected_baseline": baseline_name,
            "selection_rule": "highest 5-fold OOF macro-F1 among the four predefined baseline models",
            "comparison": comp.to_dict(orient="records"),
        },
    )
    return oof_all, test_all


def main() -> None:
    started = time.time()
    set_seed(SEED)
    configure_plotting()
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    data = np.load(PROCESSED / "ecg5000" / "ecg5000.npz")
    X_train, y_train = data["X_train"], data["y_train"].astype(int)
    X_test, y_test = data["X_test"], data["y_test"].astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    write_json(
        OUT / "run_metadata.json",
        {
            "environment": environment_info(),
            "protocol": {
                "train_percent": "official 500",
                "test_percent": "official 4500",
                "baseline_cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42), shared across models",
                "primary_selection_metric": "macro-F1 (equal class weights), with accuracy reported alongside",
                "test_usage": "only for final comparison; no model or hyperparameter selected on test",
            },
        },
    )

    plot_overview(X_train, y_train, X_test, y_test)
    models, trained, oof_df, test_df = run_baselines(X_train, y_train, X_test, y_test, cv)
    run_learning_curves(X_train, y_train, cv)
    kmeans_metrics = run_kmeans(X_train, y_train, X_test, y_test)

    best_key = oof_df.sort_values(["f1_macro", "accuracy"], ascending=False).iloc[0]["model"]
    best_display = DISPLAY[best_key]
    print(f"[ECG] best baseline by OOF macro-F1: {best_key} ({best_display})", flush=True)
    write_json(
        OUT / "best_baseline.json",
        {
            "model_key": best_key,
            "display": best_display,
            "rule": "highest OOF macro-F1; accuracy as tie-breaker",
            "cv_metrics": oof_df.loc[oof_df.model == best_key].iloc[0].to_dict(),
            "test_metrics": test_df.loc[test_df.model == best_key].iloc[0].to_dict(),
        },
    )

    if best_key != "rbf_svm":
        raise RuntimeError(
            "The recorded tuning procedure is specific to RBF-SVM; rerun the comparison and update the tuning grid."
        )
    best_model, best_config, tuning = tune_svm(X_train, y_train, cv)
    opt_metrics, opt_oof, opt_pred, opt_report = evaluate_optimized(
        best_model, best_config, X_train, y_train, X_test, y_test, cv, best_key
    )
    oof_all, test_all = save_final_tables(
        oof_df, test_df, opt_metrics, opt_oof, best_key, best_display
    )
    plot_model_comparison(test_all, oof_all)
    plot_tuning_curve(tuning, best_config)

    # Training vs validation curves for the tuned pipeline as well.
    write_json(
        OUT / "summary.json",
        {
            "best_baseline": best_key,
            "best_baseline_display": best_display,
            "optimized_config": best_config,
            "optimized_test_metrics": opt_metrics,
            "kmeans_metrics": kmeans_metrics,
            "elapsed_seconds": round(time.time() - started, 1),
        },
    )
    print("[ECG] finished in", round(time.time() - started, 1), "s", flush=True)
    print("[ECG] baseline test metrics:\n", test_df[["display", "accuracy", "f1_macro", "roc_auc_ovr_macro"]].round(4).to_string(index=False), flush=True)
    print("[ECG] optimized test metrics:", {k: round(float(v), 4) for k, v in opt_metrics.items() if isinstance(v, (int, float, np.floating))}, flush=True)
    print("[ECG] optimized config:", best_config, flush=True)
    print("[ECG] KMeans:", {k: round(float(v), 4) for k, v in kmeans_metrics.items() if isinstance(v, (int, float))}, flush=True)


if __name__ == "__main__":
    main()
