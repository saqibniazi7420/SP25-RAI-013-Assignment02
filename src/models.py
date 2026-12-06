"""
Model builders and evaluators for ML classifiers (SVM, LR, RF, MNB) and BERT-base.
Follows the architectures and hyperparameters specified in Khan et al. (2025).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.preprocessing import ID_TO_LABEL


def get_ml_classifier(name: str, random_state: int = 42):
    """Instantiate one of the four ML classifiers evaluated in the paper."""
    key = name.upper()
    if key == "SVM":
        return LinearSVC(C=1.0, random_state=random_state, dual="auto")
    if key == "LR":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    if key == "RF":
        return RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)
    if key == "MNB":
        return MultinomialNB(alpha=1.0)
    raise ValueError(f"Unsupported ML classifier: {name}")


def train_and_evaluate_ml(
    clf_name: str,
    X_train,
    y_train,
    X_test,
    y_test,
    random_state: int = 42,
):
    """
    Train an ML classifier and compute overall + per-class metrics.
    For MultinomialNB on Word2Vec features (which can contain negatives),
    applies MinMaxScaler to ensure non-negative inputs.
    """
    clf = get_ml_classifier(clf_name, random_state=random_state)
    scaler = None
    X_tr, X_te = X_train, X_test

    if clf_name.upper() == "MNB" and isinstance(X_train, np.ndarray) and X_train.min() < 0:
        scaler = MinMaxScaler()
        X_tr = scaler.fit_transform(X_train)
        X_te = scaler.transform(X_test)

    clf.fit(X_tr, y_train)
    y_pred = clf.predict(X_te)
    metrics = compute_detailed_metrics(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=[ID_TO_LABEL[i] for i in range(3)],
        output_dict=True,
        zero_division=0,
    )
    return clf, scaler, metrics, cm, report, y_pred


def compute_detailed_metrics(y_true, y_pred) -> Dict[str, float]:
    """Compute Accuracy, Macro/Weighted P/R/F1, and per-class P/R/F1."""
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )

    metrics = {
        "accuracy": acc,
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(p_weighted),
        "recall_weighted": float(r_weighted),
        "f1_weighted": float(f1_weighted),
    }
    for idx, label in ID_TO_LABEL.items():
        metrics[f"precision_{label}"] = float(p_cls[idx])
        metrics[f"recall_{label}"] = float(r_cls[idx])
        metrics[f"f1_{label}"] = float(f1_cls[idx])
    return metrics


class TweetBertDataset(Dataset):
    """PyTorch Dataset wrapping tokenized tweets for BERT-base classification."""

    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_len: int = 80):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


@dataclass
class BertTrainHistory:
    train_loss: List[float]
    val_loss: List[float]
    train_acc: List[float]
    val_acc: List[float]


def train_and_evaluate_bert(
    train_texts: List[str],
    train_labels: List[int],
    val_texts: List[str],
    val_labels: List[int],
    test_texts: List[str],
    test_labels: List[int],
    model_name: str = "bert-base-uncased",
    max_len: int = 80,
    batch_size: int = 16,
    eval_batch_size: int = 64,
    epochs: int = 10,
    lr: float = 3e-5,
    freeze_bottom_layers: int = 0,
    seed: int = 42,
    on_epoch_end=None,
) -> Tuple[nn.Module, AutoTokenizer, BertTrainHistory, Dict[str, float], np.ndarray, np.ndarray]:
    """
    Fine-tune BERT-base for 3-class sentiment classification using the exact
    hyperparameters from Khan et al. (2025): max_len=80, batch_size=16,
    epochs=10, lr=3e-5, Adam optimizer.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
    if freeze_bottom_layers > 0:
        for name, param in model.named_parameters():
            if "embeddings." in name or any(
                f"encoder.layer.{i}." in name for i in range(freeze_bottom_layers)
            ):
                param.requires_grad = False
    model.to(device)

    train_ds = TweetBertDataset(train_texts, train_labels, tokenizer, max_len=max_len)
    val_ds = TweetBertDataset(val_texts, val_labels, tokenizer, max_len=max_len)
    test_ds = TweetBertDataset(test_texts, test_labels, tokenizer, max_len=max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = BertTrainHistory(train_loss=[], val_loss=[], train_acc=[], val_acc=[])
    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = outputs.logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        tr_loss = total_loss / max(total, 1)
        tr_acc = correct / max(total, 1)

        val_loss, val_acc, _, _ = _eval_bert_loader(model, val_loader, criterion, device)
        history.train_loss.append(tr_loss)
        history.train_acc.append(tr_acc)
        history.val_loss.append(val_loss)
        history.val_acc.append(val_acc)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if on_epoch_end is not None:
            on_epoch_end(epoch, tr_loss, tr_acc, val_loss, val_acc)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    _, _, test_preds, test_true = _eval_bert_loader(model, test_loader, criterion, device)
    test_metrics = compute_detailed_metrics(test_true, test_preds)
    cm = confusion_matrix(test_true, test_preds, labels=[0, 1, 2])
    return model, tokenizer, history, test_metrics, cm, test_preds


@torch.no_grad()
def _eval_bert_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(outputs.logits, labels)

        total_loss += loss.item() * labels.size(0)
        all_preds.extend(outputs.logits.argmax(dim=-1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(len(all_labels), 1)
    acc = float(accuracy_score(all_labels, all_preds))
    return avg_loss, acc, np.array(all_preds), np.array(all_labels)
