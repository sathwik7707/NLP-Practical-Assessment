"""C7: Sentiment analysis of candidate feedback reusing C5 SVM and C6 NN."""

from typing import Dict, List

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_SEED
from .nn_model import MLPClassifierWrapper
from .preprocessing import clean_and_tokenize
from .representations import embed_corpus_w2v
from .svm_scratch import LinearSVMScratch


def run_sentiment_experiments(fb_df: pd.DataFrame, seed: int = RANDOM_SEED) -> Dict:
    """Compare C5 SVM and C6 NN on TF-IDF (1-2 gram) and Word2Vec features."""
    X_text = fb_df["text"].tolist()
    y = fb_df["label"].to_numpy()

    X_tr_txt, X_te_txt, y_tr, y_te = train_test_split(
        X_text, y, test_size=0.25, stratify=y, random_state=seed
    )

    # 1. TF-IDF with negation-preserving tokenisation and (1, 2)-grams
    tfidf = TfidfVectorizer(
        tokenizer=lambda t: clean_and_tokenize(t, remove_stopwords=True, keep_negations=True, lemmatize=True),
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        max_features=1500,
    )
    X_tr_tfidf = tfidf.fit_transform(X_tr_txt).toarray().astype(np.float32)
    X_te_tfidf = tfidf.transform(X_te_txt).toarray().astype(np.float32)

    # 2. Word2Vec trained on sentiment training split (negations preserved)
    tr_toks = [clean_and_tokenize(t, remove_stopwords=True, keep_negations=True, lemmatize=True) for t in X_tr_txt]
    te_toks = [clean_and_tokenize(t, remove_stopwords=True, keep_negations=True, lemmatize=True) for t in X_te_txt]

    w2v_sent = Word2Vec(
        sentences=tr_toks,
        vector_size=50,
        window=3,
        min_count=1,
        sg=1,
        epochs=50,
        workers=1,
        seed=seed,
    )
    X_tr_w2v, tr_oov = embed_corpus_w2v(tr_toks, w2v_sent, pooling="mean")
    X_te_w2v, te_oov = embed_corpus_w2v(te_toks, w2v_sent, pooling="mean")

    # Scale Word2Vec features for stable optimisation
    scaler_w2v = StandardScaler()
    X_tr_w2v_s = scaler_w2v.fit_transform(X_tr_w2v)
    X_te_w2v_s = scaler_w2v.transform(X_te_w2v)

    results: Dict[str, Dict] = {
        "split_info": {
            "train_size": int(len(y_tr)),
            "test_size": int(len(y_te)),
            "train_pos_rate": float(y_tr.mean()),
            "test_pos_rate": float(y_te.mean()),
            "w2v_test_oov_rate": float(te_oov),
        },
        "models": {},
    }

    configs = [
        ("svm_tfidf", "svm", X_tr_tfidf, X_te_tfidf),
        ("nn_tfidf", "nn", X_tr_tfidf, X_te_tfidf),
        ("svm_word2vec", "svm", X_tr_w2v_s, X_te_w2v_s),
        ("nn_word2vec", "nn", X_tr_w2v_s, X_te_w2v_s),
    ]

    for name, kind, Xtr, Xte in configs:
        if kind == "svm":
            clf = LinearSVMScratch(lr=0.1, reg_lambda=0.005, epochs=60, batch_size=32, class_weight="balanced", seed=seed)
            clf.fit(Xtr, y_tr)
            preds = clf.predict(Xte)
        else:
            clf = MLPClassifierWrapper(hidden_dim=32, dropout=0.2, lr=2e-3, epochs=50, batch_size=32, use_pos_weight=True, seed=seed)
            clf.fit(Xtr, y_tr)
            preds = clf.predict(Xte)

        cm = confusion_matrix(y_te, preds, labels=[0, 1]).tolist()
        results["models"][name] = {
            "accuracy": float(accuracy_score(y_te, preds)),
            "macro_f1": float(f1_score(y_te, preds, average="macro", zero_division=0)),
            "neg_f1": float(f1_score(y_te, preds, pos_label=0, zero_division=0)),
            "pos_f1": float(f1_score(y_te, preds, pos_label=1, zero_division=0)),
            "confusion_matrix": cm,
        }

    # Inspect negation examples in test set for error analysis
    neg_markers = ("not ", "never ", "wasn't", "didn't", "no ", "nothing ", "wouldn't")
    neg_indices = [i for i, t in enumerate(X_te_txt) if any(m in t.lower() for m in neg_markers)]
    results["split_info"]["negation_test_count"] = len(neg_indices)

    return results
