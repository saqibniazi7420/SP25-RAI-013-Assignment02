"""
Feature extraction utilities matching Khan et al. (2025):
- TF-IDF vectorization
- Word2Vec (300-dimensional embeddings averaged per tweet)
- SMOTE balancing for Variants II & III
"""

from typing import Tuple

import numpy as np
from gensim.models import Word2Vec
from imblearn.over_sampling import SMOTE
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_features(
    train_texts, test_texts, max_features: int = 5000
) -> Tuple[np.ndarray, np.ndarray, TfidfVectorizer]:
    """Fit TF-IDF on training texts and transform train/test splits."""
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return X_train, X_test, vectorizer


def build_word2vec_features(
    train_texts, test_texts, vector_size: int = 300, min_count: int = 2, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, Word2Vec]:
    """
    Train a 300-dimensional Word2Vec model on training tweets and compute
    mean-pooled document vectors for each tweet.
    """
    train_tokens = [t.split() for t in train_texts]
    test_tokens = [t.split() for t in test_texts]

    w2v = Word2Vec(
        sentences=train_tokens,
        vector_size=vector_size,
        window=5,
        min_count=min_count,
        workers=4,
        sg=1,  # Skip-gram
        seed=seed,
    )

    def _doc_vec(tokens) -> np.ndarray:
        vecs = [w2v.wv[w] for w in tokens if w in w2v.wv]
        if not vecs:
            return np.zeros(vector_size, dtype=np.float32)
        return np.mean(vecs, axis=0).astype(np.float32)

    X_train = np.vstack([_doc_vec(t) for t in train_tokens])
    X_test = np.vstack([_doc_vec(t) for t in test_tokens])
    return X_train, X_test, w2v


def apply_smote(X, y, random_state: int = 42):
    """Balance minority classes using SMOTE as described in Variants II & III."""
    smote = SMOTE(random_state=random_state)
    return smote.fit_resample(X, y)
