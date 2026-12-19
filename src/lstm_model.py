"""Bidirectional LSTM classifier (PyTorch port of the Keras model in Main_DL.py)."""

from __future__ import annotations

import copy
from collections import Counter

import numpy as np
import torch
from torch import nn


class Vocabulary:
    """Word -> id map built on the train set, like keras Tokenizer(num_words=...).

    Id 0 is padding; words outside the `size - 1` most frequent ones are dropped.
    """

    def __init__(self, size: int):
        self.size = size
        self.index: dict[str, int] = {}

    def fit(self, texts) -> Vocabulary:
        counts = Counter(word for text in texts for word in text.split())
        top = [w for w, _ in counts.most_common(self.size - 1)]
        self.index = {w: i + 1 for i, w in enumerate(top)}
        return self

    def encode(self, texts, max_len: int) -> np.ndarray:
        """Keep the first `max_len` known words and pad at the end with 0."""
        out = np.zeros((len(texts), max_len), dtype=np.int64)
        for row, text in enumerate(texts):
            ids = [self.index[w] for w in text.split() if w in self.index][:max_len]
            if ids:
                out[row, : len(ids)] = ids
        return out


class BiLSTMClassifier(nn.Module):
    def __init__(self, p, n_classes: int):
        super().__init__()
        self.embedding = nn.Embedding(p.vocab_size, p.emb_dim, padding_idx=0)
        self.spatial_dropout = nn.Dropout1d(p.spatial_dropout)  # drops whole embedding channels
        self.lstm = nn.LSTM(p.emb_dim, p.hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Dropout(p.dropout),
            nn.Linear(2 * p.hidden, p.dense),
            nn.ReLU(),
            nn.Dropout(p.dropout),
            nn.Linear(p.dense, n_classes),
        )
        self._init_like_keras()

    def _init_like_keras(self) -> None:
        """Keras initialisation. PyTorch's N(0, 1) embeddings, scaled up by the strong
        spatial dropout, saturate the LSTM gates and the model barely learns."""
        nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            else:  # biases; gates are ordered input, forget, cell, output
                nn.init.zeros_(param)
                if "bias_ih" in name:
                    hidden = param.shape[0] // 4
                    param.data[hidden : 2 * hidden] = 1.0  # unit_forget_bias=True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)  # (batch, len, emb)
        emb = self.spatial_dropout(emb.transpose(1, 2)).transpose(1, 2)
        # No packed sequences: on CPU they are about 5x slower than plain padded batches.
        # Instead, with padding at the end, read the forward state at the last real word and
        # the backward state at the first word, so no direction ends on a run of padding.
        out, _ = self.lstm(emb)  # (batch, len, 2 * hidden)
        hidden = out.shape[2] // 2
        last = ((x != 0).sum(1) - 1).clamp(min=0)
        forward = out[torch.arange(len(x)), last, :hidden]
        backward = out[:, 0, hidden:]
        return self.head(torch.cat([forward, backward], dim=1))


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _batches(data, batch_size: int, shuffle: bool, generator=None):
    """Yield (ids, labels) batches from data = (ids, labels)."""
    x, y = data
    order = torch.randperm(len(x), generator=generator) if shuffle else torch.arange(len(x))
    for start in range(0, len(x), batch_size):
        idx = order[start : start + batch_size]
        yield x[idx], y[idx]


def _run_epoch(model, data, batch_size, device, loss_fn, optimizer=None, generator=None):
    """One pass over `data`; trains when an optimizer is given. Returns (loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct = 0.0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in _batches(data, batch_size, training, generator):
            logits = model(xb.to(device))
            loss = loss_fn(logits, yb.to(device))
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(xb)
            correct += (logits.argmax(1).cpu() == yb).sum().item()
    return total_loss / len(data[0]), correct / len(data[0])


def fit(model, train_data, val_data, p, device, seed: int, on_epoch=None):
    """Adam + early stopping on val accuracy + ReduceLROnPlateau on val loss (as in Keras).

    Returns the model with its best weights and the best validation accuracy.
    """
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=p.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=p.lr_factor, patience=p.lr_patience
    )
    generator = torch.Generator().manual_seed(seed)
    best_acc, best_state, stale = -1.0, None, 0

    for epoch in range(p.epochs):
        train_loss, train_acc = _run_epoch(
            model, train_data, p.batch_size, device, loss_fn, optimizer, generator
        )
        val_loss, val_acc = _run_epoch(model, val_data, p.batch_size, device, loss_fn)
        scheduler.step(val_loss)
        if on_epoch:
            on_epoch(epoch, train_loss, train_acc, val_loss, val_acc)
        if val_acc > best_acc:
            best_acc, best_state, stale = val_acc, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= p.patience:
                break
    model.load_state_dict(best_state)
    return model, best_acc


def predict(model, x, batch_size: int, device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            preds.append(model(x[start : start + batch_size].to(device)).argmax(1).cpu())
    return torch.cat(preds).numpy()
