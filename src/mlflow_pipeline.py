"""
End-to-end experiment runner with MLflow Tracking & Model Registry.

Logs:
- All hyperparameters, variant configs, feature types, and SMOTE ablation modes
- Evaluation metrics (Accuracy, Macro/Weighted & Per-class Precision, Recall, F1)
- Epoch-by-epoch BERT training/validation accuracy & loss curves
- Confusion matrices, training curve plots, and classification reports as artifacts
- Trained models to MLflow + registers the best-performing model in MLflow Model Registry
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import RandomOverSampler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import load_airline_dataset
from src.features import apply_smote, build_tfidf_features, build_word2vec_features
from src.models import (
    get_ml_classifier,
    train_and_evaluate_bert,
    train_and_evaluate_ml,
)
from src.preprocessing import ID_TO_LABEL, LABEL_MAP, TextPreprocessor

EXPERIMENT_NAME = "Emoji_Fused_Airline_Sentiment_Analysis"
REGISTERED_MODEL_NAME = "Airline_Emoji_Sentiment_Best_Model"


def configure_mlflow(tracking_uri: str = "sqlite:///mlflow.db") -> MlflowClient:
    """Configure SQLite-backed MLflow tracking URI so Model Registry works locally."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    return MlflowClient(tracking_uri=tracking_uri)


def save_confusion_matrix_plot(cm: np.ndarray, title: str, out_path: Path) -> None:
    """Save a clean confusion matrix heatmap for MLflow artifact logging."""
    fig, ax = plt.subplots(figsize=(6, 5))
    labels = [ID_TO_LABEL[i].capitalize() for i in range(3)]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted Sentiment")
    ax.set_ylabel("Actual Sentiment")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_bert_history_plot(history, variant_label: str, out_path: Path) -> None:
    """Save training/validation accuracy and loss curves (mirrors Figs. 7 & 8)."""
    epochs = range(1, len(history.train_acc) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history.train_acc, marker="o", label="Training Accuracy")
    axes[0].plot(epochs, history.val_acc, marker="s", label="Validation Accuracy")
    axes[0].set_title(f"BERT-base Accuracy ({variant_label})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, history.train_loss, marker="o", label="Training Loss")
    axes[1].plot(epochs, history.val_loss, marker="s", label="Validation Loss")
    axes[1].set_title(f"BERT-base Loss ({variant_label})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_ml_experiments(
    df: pd.DataFrame,
    artifacts_dir: Path,
    variants: List[str] = ("variant_1", "variant_2", "variant_3"),
    classifiers: List[str] = ("SVM", "LR", "RF", "MNB"),
    smote_modes: List[str] = ("train_only", "full_dataset_paper_style"),
    seed: int = 42,
) -> pd.DataFrame:
    """
    Run all ML classifier experiments across Variants I, II, III and Feature types
    (TF-IDF and Word2Vec 300d), logging every run to MLflow.
    """
    results: List[Dict] = []
    y_all = df["airline_sentiment"].map(LABEL_MAP).values

    for variant in variants:
        prep = TextPreprocessor(variant=variant, apply_stemming=True)
        cleaned_texts = df["text"].apply(prep.clean_for_ml).tolist()

        # Variant I has no SMOTE; Variants II & III test SMOTE balancing
        variant_smote_modes = ["none"] if variant == "variant_1" else list(smote_modes)

        for smote_mode in variant_smote_modes:
            for feat_type in ("tfidf", "word2vec"):
                if smote_mode == "none":
                    X_tr_txt, X_te_txt, y_tr, y_te = train_test_split(
                        cleaned_texts, y_all, test_size=0.20, random_state=seed, stratify=y_all
                    )
                    if feat_type == "tfidf":
                        X_tr, X_te, vec = build_tfidf_features(X_tr_txt, X_te_txt)
                    else:
                        X_tr, X_te, vec = build_word2vec_features(X_tr_txt, X_te_txt, seed=seed)
                elif smote_mode == "train_only":
                    X_tr_txt, X_te_txt, y_tr, y_te = train_test_split(
                        cleaned_texts, y_all, test_size=0.20, random_state=seed, stratify=y_all
                    )
                    if feat_type == "tfidf":
                        X_tr, X_te, vec = build_tfidf_features(X_tr_txt, X_te_txt)
                    else:
                        X_tr, X_te, vec = build_word2vec_features(X_tr_txt, X_te_txt, seed=seed)
                    X_tr, y_tr = apply_smote(X_tr, y_tr, random_state=seed)
                else:  # full_dataset_paper_style (SMOTE applied before 80:20 split as described in Fig. 5)
                    if feat_type == "tfidf":
                        vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
                        X_full = vec.fit_transform(cleaned_texts)
                    else:
                        X_full, _, vec = build_word2vec_features(cleaned_texts, cleaned_texts[:10], seed=seed)
                    X_bal, y_bal = apply_smote(X_full, y_all, random_state=seed)
                    X_tr, X_te, y_tr, y_te = train_test_split(
                        X_bal, y_bal, test_size=0.20, random_state=seed, stratify=y_bal
                    )

                for clf_name in classifiers:
                    run_name = f"{clf_name}_{variant}_{feat_type}_{smote_mode}"
                    with mlflow.start_run(run_name=run_name) as run:
                        clf, scaler, metrics, cm, report, _ = train_and_evaluate_ml(
                            clf_name, X_tr, y_tr, X_te, y_te, random_state=seed
                        )

                        mlflow.log_params(
                            {
                                "model_family": "Traditional_ML",
                                "classifier": clf_name,
                                "variant": variant,
                                "feature_extractor": feat_type,
                                "smote_mode": smote_mode,
                                "test_size": 0.20,
                                "random_state": seed,
                                "train_samples": int(len(y_tr)),
                                "test_samples": int(len(y_te)),
                            }
                        )
                        mlflow.log_metrics(metrics)

                        cm_path = artifacts_dir / f"cm_{run_name}.png"
                        save_confusion_matrix_plot(
                            cm, f"{clf_name} ({variant}, {feat_type}, {smote_mode})", cm_path
                        )
                        mlflow.log_artifact(str(cm_path), artifact_path="plots")

                        rep_path = artifacts_dir / f"report_{run_name}.json"
                        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                        mlflow.log_artifact(str(rep_path), artifact_path="reports")

                        # Log TF-IDF models as end-to-end Pipeline so registry inference takes text directly
                        if feat_type == "tfidf" and smote_mode != "full_dataset_paper_style":
                            deploy_pipe = Pipeline([("vectorizer", vec), ("classifier", clf)])
                            mlflow.sklearn.log_model(
                                deploy_pipe,
                                name="model",
                                serialization_format="cloudpickle",
                            )
                        else:
                            mlflow.sklearn.log_model(
                                clf,
                                name="model",
                                serialization_format="cloudpickle",
                            )

                        results.append(
                            {
                                "run_id": run.info.run_id,
                                "run_name": run_name,
                                "classifier": clf_name,
                                "variant": variant,
                                "feature_extractor": feat_type,
                                "smote_mode": smote_mode,
                                **metrics,
                            }
                        )

    return pd.DataFrame(results)


def run_bert_experiments(
    df: pd.DataFrame,
    artifacts_dir: Path,
    variants: List[str] = ("variant_1", "variant_2", "variant_3"),
    model_name: str = "bert-base-uncased",
    max_len: int = 80,
    batch_size: int = 16,
    epochs: int = 10,
    lr: float = 3e-5,
    freeze_bottom_layers: int = 0,
    seed: int = 42,
    max_train_samples: Optional[int] = None,
) -> pd.DataFrame:
    """
    Fine-tune BERT-base across Variants I, II, III using an 80:10:10 split
    and log per-epoch curves, final test metrics, and PyTorch model to MLflow.
    """
    results: List[Dict] = []
    y_all = df["airline_sentiment"].map(LABEL_MAP).values
    local_cache = Path(".cache/bert-base-uncased")
    resolved_model = str(local_cache) if model_name == "bert-base-uncased" and local_cache.exists() else model_name

    for variant in variants:
        prep = TextPreprocessor(variant=variant, apply_stemming=False)
        cleaned_texts = df["text"].apply(prep.clean_for_bert).tolist()

        # 80:10:10 stratified split
        X_train, X_temp, y_train, y_temp = train_test_split(
            cleaned_texts, y_all, test_size=0.20, random_state=seed, stratify=y_all
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
        )

        # Balance training set for Variants II & III (text-space oversampling
        # corresponding to the paper's class balancing step before BERT fine-tuning)
        smote_mode = "none"
        if variant in ("variant_2", "variant_3"):
            ros = RandomOverSampler(random_state=seed)
            idx = np.arange(len(X_train)).reshape(-1, 1)
            idx_bal, y_train_bal = ros.fit_resample(idx, y_train)
            X_train = [X_train[i[0]] for i in idx_bal]
            y_train = y_train_bal.tolist()
            smote_mode = "train_oversample"

        if max_train_samples is not None and len(X_train) > max_train_samples:
            X_train, _, y_train, _ = train_test_split(
                X_train, y_train, train_size=max_train_samples, random_state=seed, stratify=y_train
            )

        run_name = f"BERT_{variant}"
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    "model_family": "Transformer_DL",
                    "classifier": model_name,
                    "variant": variant,
                    "feature_extractor": "bert_embeddings",
                    "smote_mode": smote_mode,
                    "max_len": max_len,
                    "batch_size": batch_size,
                    "epochs": epochs,
                    "learning_rate": lr,
                    "freeze_bottom_layers": freeze_bottom_layers,
                    "optimizer": "Adam",
                    "split_ratio": "80:10:10",
                    "train_samples": int(len(X_train)),
                    "val_samples": int(len(X_val)),
                    "test_samples": int(len(X_test)),
                }
            )

            def _log_epoch(ep, tr_loss, tr_acc, va_loss, va_acc):
                print(
                    f"[{variant}] Epoch {ep}/{epochs} | "
                    f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
                    f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}",
                    flush=True,
                )
                mlflow.log_metrics(
                    {
                        "train_loss": tr_loss,
                        "train_acc": tr_acc,
                        "val_loss": va_loss,
                        "val_acc": va_acc,
                    },
                    step=ep,
                )

            model, tokenizer, history, metrics, cm, _ = train_and_evaluate_bert(
                X_train,
                list(y_train),
                X_val,
                list(y_val),
                X_test,
                list(y_test),
                model_name=resolved_model,
                max_len=max_len,
                batch_size=batch_size,
                epochs=epochs,
                lr=lr,
                freeze_bottom_layers=freeze_bottom_layers,
                seed=seed,
                on_epoch_end=_log_epoch,
            )

            mlflow.log_metrics(metrics)

            cm_path = artifacts_dir / f"cm_{run_name}.png"
            save_confusion_matrix_plot(cm, f"BERT ({variant})", cm_path)
            mlflow.log_artifact(str(cm_path), artifact_path="plots")

            curve_path = artifacts_dir / f"curves_{run_name}.png"
            save_bert_history_plot(history, variant, curve_path)
            mlflow.log_artifact(str(curve_path), artifact_path="plots")

            mlflow.pytorch.log_model(model, name="model")

            results.append(
                {
                    "run_id": run.info.run_id,
                    "run_name": run_name,
                    "classifier": model_name,
                    "variant": variant,
                    "feature_extractor": "bert_embeddings",
                    "smote_mode": smote_mode,
                    **metrics,
                }
            )

    return pd.DataFrame(results)


def register_best_model(
    client: MlflowClient,
    results_df: pd.DataFrame,
    registered_name: str = REGISTERED_MODEL_NAME,
    prefer_leak_free: bool = True,
) -> Dict[str, str]:
    """
    Register the best-performing run in the MLflow Model Registry and assign
    the `@champion` alias for deployment verification.
    """
    candidates = results_df.copy()
    if prefer_leak_free and "smote_mode" in candidates.columns:
        clean = candidates[candidates["smote_mode"] != "full_dataset_paper_style"]
        if not clean.empty:
            candidates = clean

    best_row = candidates.sort_values(by=["accuracy", "f1_macro"], ascending=False).iloc[0]
    model_uri = f"runs:/{best_row['run_id']}/model"

    mv = mlflow.register_model(model_uri=model_uri, name=registered_name)
    client.set_registered_model_alias(registered_name, "champion", mv.version)
    client.update_model_version(
        name=registered_name,
        version=mv.version,
        description=(
            f"Best model: {best_row['classifier']} | {best_row['variant']} | "
            f"features={best_row['feature_extractor']} | acc={best_row['accuracy']:.4f} | "
            f"f1_macro={best_row['f1_macro']:.4f}"
        ),
    )
    return {
        "registered_name": registered_name,
        "version": str(mv.version),
        "run_id": str(best_row["run_id"]),
        "run_name": str(best_row["run_name"]),
        "accuracy": f"{best_row['accuracy']:.4f}",
        "f1_macro": f"{best_row['f1_macro']:.4f}",
    }


def main():
    parser = argparse.ArgumentParser(description="Run Emoji-Fused SA experiments with MLflow")
    parser.add_argument("--data-path", default="data/Tweets.csv")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--skip-bert", action="store_true")
    parser.add_argument("--bert-only", action="store_true")
    parser.add_argument("--bert-model", default="bert-base-uncased")
    parser.add_argument("--bert-epochs", type=int, default=10)
    parser.add_argument("--bert-max-train", type=int, default=None)
    parser.add_argument("--bert-freeze-layers", type=int, default=0)
    args = parser.parse_args()

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    client = configure_mlflow(args.tracking_uri)
    df = load_airline_dataset(args.data_path)
    print(f"Loaded dataset: {len(df)} tweets | Class counts:\n{df['airline_sentiment'].value_counts()}")

    results_csv = artifacts_dir / "experiment_results.csv"
    if args.bert_only and results_csv.exists():
        all_df = pd.read_csv(results_csv)
    else:
        all_df = run_ml_experiments(df, artifacts_dir)

    if not args.skip_bert:
        bert_df = run_bert_experiments(
            df,
            artifacts_dir,
            model_name=args.bert_model,
            epochs=args.bert_epochs,
            freeze_bottom_layers=args.bert_freeze_layers,
            max_train_samples=args.bert_max_train,
        )
        all_df = pd.concat([all_df, bert_df], ignore_index=True)

    all_df.to_csv(results_csv, index=False)
    reg_info = register_best_model(client, all_df)
    print("Registered Best Model:", json.dumps(reg_info, indent=2))


if __name__ == "__main__":
    main()
