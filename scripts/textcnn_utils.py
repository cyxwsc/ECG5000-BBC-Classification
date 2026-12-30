"""Dataset, vocabulary, TextCNN and training helpers for the bonus task."""

from __future__ import annotations

import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
PAD_ID = 0
UNK_ID = 1


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def build_vocab(
    texts: list[str],
    max_vocab: int = 20000,
    min_freq: int = 2,
) -> tuple[dict[str, int], Counter, int]:
    counts: Counter = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    kept = [
        (token, count)
        for token, count in counts.items()
        if count >= min_freq and token not in vocab
    ]
    kept.sort(key=lambda item: (-item[1], item[0]))
    for token, _ in kept[: max_vocab - len(vocab)]:
        vocab[token] = len(vocab)
    covered = int(sum(counts[token] for token in vocab if token not in {"<pad>", "<unk>"}))
    return vocab, counts, covered


def encode_texts(
    texts: list[str],
    vocab: dict[str, int],
    max_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    encoded = np.zeros((len(texts), max_len), dtype=np.int64)
    lengths = np.zeros(len(texts), dtype=np.int64)
    for i, text in enumerate(texts):
        ids = [vocab.get(token, UNK_ID) for token in tokenize(text)[:max_len]]
        lengths[i] = max(1, len(ids))
        encoded[i, : len(ids)] = ids
    return encoded, lengths


def set_torch_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TextCNN(nn.Module):
    """Kim-style convolutional text classifier with masked max-over-time pooling."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 5,
        embedding_dim: int = 128,
        num_filters: int = 100,
        kernel_sizes: tuple[int, ...] = (3, 4, 5),
        dropout: float = 0.5,
        padding_idx: int = PAD_ID,
    ) -> None:
        super().__init__()
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.convolutions = nn.ModuleList(
            [nn.Conv1d(embedding_dim, num_filters, kernel_size=k) for k in kernel_sizes]
        )
        self.kernel_sizes = tuple(kernel_sizes)
        self.num_filters = num_filters
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters * len(kernel_sizes), num_classes)

        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
        with torch.no_grad():
            self.embedding.weight[padding_idx].zero_()
        nn.init.kaiming_uniform_(self.classifier.weight, nonlinearity="relu")
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lengths = (x != self.padding_idx).sum(dim=1)
        embedded = self.embedding(x).transpose(1, 2)  # B x E x L
        features: list[torch.Tensor] = []
        for kernel_size, conv in zip(self.kernel_sizes, self.convolutions):
            activated = torch.relu(conv(embedded))  # B x filters x L_out
            out_len = activated.size(2)
            positions = torch.arange(out_len, device=x.device).unsqueeze(0)
            valid = positions <= (lengths - kernel_size).unsqueeze(1)
            # All sequences in the corpus are longer than the largest kernel.
            # The fallback keeps the operation finite even for a very short input.
            no_valid = ~valid.any(dim=1)
            if no_valid.any():
                valid[no_valid, 0] = True
            activated = activated.masked_fill(~valid.unsqueeze(1), -1e9)
            features.append(activated.max(dim=2).values)
        pooled = torch.cat(features, dim=1)
        return self.classifier(self.dropout(pooled))


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    model.eval()
    total_loss = 0.0
    total = 0
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            total += len(yb)
            all_logits.append(logits.detach().cpu())
            all_labels.append(yb.detach().cpu())
    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    pred = logits.argmax(axis=1)
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": accuracy_score(labels, pred),
        "balanced_accuracy": balanced_accuracy_score(labels, pred),
        "macro_f1": f1_score(labels, pred, labels=list(range(5)), average="macro", zero_division=0),
        "logits": logits,
        "labels": labels,
    }


def train_textcnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    vocab_size: int,
    config: dict,
    seed: int,
    device: torch.device,
    verbose: bool = False,
) -> dict:
    """Train one TextCNN; checkpoint selection and early stopping use validation only."""
    set_torch_seed(seed)
    model = TextCNN(
        vocab_size=vocab_size,
        num_classes=5,
        embedding_dim=int(config["embedding_dim"]),
        num_filters=int(config["num_filters"]),
        kernel_sizes=tuple(int(k) for k in config["kernel_sizes"]),
        dropout=float(config["dropout"]),
    ).to(device)
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.long),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.long),
        torch.tensor(y_val, dtype=torch.long),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    batch_size = int(config["batch_size"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=float(config.get("label_smoothing", 0.0)))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history: list[dict] = []
    start = time.time()

    for epoch in range(1, int(config["epochs"]) + 1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += len(yb)
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val = _evaluate_loader(model, val_loader, criterion, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_balanced_accuracy": val["balanced_accuracy"],
            "val_macro_f1": val["macro_f1"],
            "learning_rate": float(config["lr"]),
            "epoch_seconds": time.time() - epoch_start,
        }
        history.append(row)
        improvement = val["macro_f1"] > best_f1 + 1e-5
        tie_improvement = abs(val["macro_f1"] - best_f1) <= 1e-5 and val["loss"] < best_loss - 1e-6
        if best_state is None or improvement or tie_improvement:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_f1 = float(val["macro_f1"])
            best_loss = float(val["loss"])
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
        if verbose:
            print(
                f"  epoch {epoch:02d} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val['loss']:.4f} val_acc={val['accuracy']:.4f} val_f1={val['macro_f1']:.4f}",
                flush=True,
            )
        if patience_counter >= int(config["patience"]):
            break

    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)
    val_best = _evaluate_loader(model, val_loader, criterion, device)
    return {
        "model": model,
        "state_dict": best_state,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_loss": best_loss,
        "best_val_metrics": val_best,
        "elapsed_seconds": time.time() - start,
        "config": dict(config),
        "seed": seed,
    }


def predict_textcnn(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    config: dict,
    device: torch.device,
) -> dict:
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.long), torch.tensor(y, dtype=torch.long)
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    model.eval()
    logits_list = []
    with torch.no_grad():
        for xb, _ in loader:
            logits_list.append(model(xb.to(device)).detach().cpu())
    logits = torch.cat(logits_list).numpy()
    probabilities = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    return {
        "logits": logits,
        "probabilities": probabilities,
        "pred": probabilities.argmax(axis=1),
        "labels": y.astype(int),
    }


def save_checkpoint(
    path: Path,
    state_dict: dict[str, torch.Tensor],
    config: dict,
    vocab_size: int,
    seed: int,
    best_epoch: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": state_dict,
            "config": dict(config),
            "vocab_size": int(vocab_size),
            "num_classes": 5,
            "seed": int(seed),
            "best_epoch": int(best_epoch),
            "label_order": ["business", "entertainment", "politics", "sport", "tech"],
        },
        path,
    )
