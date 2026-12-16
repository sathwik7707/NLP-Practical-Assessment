"""C2: TF-IDF baseline and custom Word2Vec (CBOW & Skip-gram) document representations."""

from typing import Dict, List, Optional, Tuple

import numpy as np
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import RANDOM_SEED
from .preprocessing import clean_and_tokenize


def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Safe cosine similarity handling zero-norm vectors (e.g. all-OOV documents)."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute pairwise cosine similarity matrix between rows of A (m, d) and B (n, d)."""
    A_norm = np.linalg.norm(A, axis=1, keepdims=True)
    B_norm = np.linalg.norm(B, axis=1, keepdims=True)
    A_safe = np.where(A_norm > eps, A / np.maximum(A_norm, eps), 0.0)
    B_safe = np.where(B_norm > eps, B / np.maximum(B_norm, eps), 0.0)
    return A_safe @ B_safe.T


class TfidfRepresentation:
    """TF-IDF baseline document representation."""

    def __init__(self, max_features: int = 5000, ngram_range: Tuple[int, int] = (1, 2)):
        self.vectorizer = TfidfVectorizer(
            tokenizer=lambda txt: clean_and_tokenize(txt, remove_stopwords=True, lemmatize=True),
            token_pattern=None,
            lowercase=False,
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
        )

    def fit(self, texts: List[str]) -> "TfidfRepresentation":
        self.vectorizer.fit(texts)
        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray().astype(np.float32)

    def get_idf_map(self) -> Dict[str, float]:
        vocab = self.vectorizer.vocabulary_
        idfs = self.vectorizer.idf_
        return {term: float(idfs[idx]) for term, idx in vocab.items()}


def train_word2vec_models(
    tokenized_docs: List[List[str]],
    seed: int = RANDOM_SEED,
) -> Dict[str, Word2Vec]:
    """Train gensim Word2Vec models across CBOW/Skip-gram, dims=[50, 100], windows=[3, 5]."""
    configs = [
        ("cbow_d50_w3", 0, 50, 3),
        ("cbow_d100_w5", 0, 100, 5),
        ("sg_d50_w3", 1, 50, 3),
        ("sg_d100_w5", 1, 100, 5),
        ("sg_d100_w3", 1, 100, 3),
    ]
    models: Dict[str, Word2Vec] = {}
    for name, sg, dim, win in configs:
        model = Word2Vec(
            sentences=tokenized_docs,
            vector_size=dim,
            window=win,
            min_count=2,
            sg=sg,
            epochs=35,
            workers=1,  # deterministic training
            seed=seed,
        )
        models[name] = model
    return models


def embed_document_w2v(
    tokens: List[str],
    w2v_model: Word2Vec,
    pooling: str = "mean",
    idf_map: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, int, int]:
    """Compute a document vector via mean pooling or TF-IDF-weighted mean pooling.

    OOV handling: tokens absent from w2v_model.wv are skipped (and counted).
    If all tokens are OOV, returns a zero vector of length vector_size.

    Returns:
        (doc_vector, in_vocab_count, oov_count)
    """
    dim = w2v_model.wv.vector_size
    wv = w2v_model.wv
    vecs = []
    weights = []
    oov_count = 0

    for tok in tokens:
        if tok in wv:
            vecs.append(wv[tok])
            if pooling == "tfidf" and idf_map is not None:
                weights.append(idf_map.get(tok, 1.0))
            else:
                weights.append(1.0)
        else:
            oov_count += 1

    if not vecs:
        return np.zeros(dim, dtype=np.float32), 0, oov_count

    mat = np.vstack(vecs).astype(np.float32)
    w = np.array(weights, dtype=np.float32)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return mat.mean(axis=0), len(vecs), oov_count
    doc_vec = (mat * w[:, None]).sum(axis=0) / w_sum
    return doc_vec.astype(np.float32), len(vecs), oov_count


def embed_corpus_w2v(
    tokenized_docs: List[List[str]],
    w2v_model: Word2Vec,
    pooling: str = "mean",
    idf_map: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, float]:
    """Embed a list of tokenised documents and return (matrix, oov_rate)."""
    vecs = []
    total_in = 0
    total_oov = 0
    for toks in tokenized_docs:
        v, n_in, n_oov = embed_document_w2v(toks, w2v_model, pooling=pooling, idf_map=idf_map)
        vecs.append(v)
        total_in += n_in
        total_oov += n_oov
    total_toks = total_in + total_oov
    oov_rate = (total_oov / total_toks) if total_toks > 0 else 0.0
    return np.vstack(vecs).astype(np.float32), oov_rate


def nearest_neighbour_sanity_checks(
    models: Dict[str, Word2Vec],
    probe_words: Optional[List[str]] = None,
    topn: int = 5,
) -> Dict[str, Dict[str, List[Tuple[str, float]]]]:
    """Run nearest-neighbour sanity checks for key domain terms across Word2Vec models."""
    if probe_words is None:
        probe_words = ["python", "sql", "kubernetes", "agile"]
    results: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
    for name, model in models.items():
        results[name] = {}
        for word in probe_words:
            if word in model.wv:
                nn = model.wv.most_similar(word, topn=topn)
                results[name][word] = [(w, round(float(s), 4)) for w, s in nn]
            else:
                results[name][word] = []
    return results
