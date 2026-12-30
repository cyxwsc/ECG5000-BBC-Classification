"""Shared paths, plotting style and serialization helpers."""

from __future__ import annotations

import json
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
REPORT = ROOT / "report"
SEED = 42

ECG_LABELS = [1, 2, 3, 4, 5]
ECG_NAMES = {1: "N", 2: "R-on-T PVC", 3: "PVC", 4: "SP/EB", 5: "UB"}
BBC_LABELS = ["business", "entertainment", "politics", "sport", "tech"]
BBC_NAMES_ZH = {
    "business": "商业",
    "entertainment": "娱乐",
    "politics": "政治",
    "sport": "体育",
    "tech": "科技",
}

COLORS = {
    "navy": "#253494",
    "blue": "#2C7FB8",
    "teal": "#41B6C4",
    "gold": "#F2A900",
    "orange": "#E76F51",
    "red": "#C0392B",
    "green": "#2A9D8F",
    "gray": "#6B7280",
    "light": "#E5E7EB",
}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 260,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "legend.frameon": False,
            "grid.color": "#D1D5DB",
            "grid.alpha": 0.55,
            "grid.linewidth": 0.6,
        }
    )
    sns.set_context("notebook")


def save_figure(fig: plt.Figure, path: Path, tight: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.savefig(path, dpi=260, bbox_inches="tight", facecolor="white")
    else:
        fig.savefig(path, dpi=260, facecolor="white")
    plt.close(fig)


def _json_default(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value)!r}")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def environment_info() -> dict:
    import matplotlib
    import pandas
    import scipy
    import sklearn

    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "seed": SEED,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info
