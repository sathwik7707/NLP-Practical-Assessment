"""C1: Text preprocessing, section separation, and leak-free candidate-level splitting."""

import re
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import RANDOM_SEED

# Compact, deterministic English stopword list (avoids offline NLTK corpus dependency)
STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
    "from", "has", "have", "had", "he", "her", "his", "in", "into", "is", "it",
    "its", "of", "on", "or", "our", "she", "that", "the", "their", "them",
    "they", "this", "to", "was", "were", "will", "with", "you", "your", "we",
    "us", "who", "which", "what", "when", "where", "how", "all", "any", "both",
    "each", "more", "most", "other", "some", "such", "than", "too", "very",
    "can", "should", "would", "could", "also", "about", "across", "using",
}

# Negation words kept for sentiment analysis (not stripped as stopwords)
NEGATION_WORDS: Set[str] = {
    "no", "not", "never", "none", "nothing", "neither", "nowhere", "hardly",
    "barely", "scarcely", "without", "dont", "don't", "didnt", "didn't",
    "wasnt", "wasn't", "werent", "weren't", "isnt", "isn't", "arent", "aren't",
    "wouldnt", "wouldn't", "couldnt", "couldn't", "shouldnt", "shouldn't",
    "cant", "can't", "wont", "won't",
}

IRREGULAR_LEMMAS: Dict[str, str] = {
    "built": "build", "led": "lead", "ran": "run", "wrote": "write",
    "driven": "drive", "conducted": "conduct", "designed": "design",
    "developed": "develop", "engineered": "engineer", "deployed": "deploy",
    "managed": "manage", "automated": "automate", "optimised": "optimise",
    "optimized": "optimise", "analysed": "analyse", "analyzed": "analyse",
    "implemented": "implement", "maintained": "maintain", "monitored": "monitor",
    "collaborated": "collaborate", "mentored": "mentor", "created": "create",
    "reduced": "reduce", "improved": "improve", "defined": "define",
    "prioritised": "prioritise", "prioritized": "prioritise",
    "tests": "test", "testing": "test", "models": "model", "modeling": "model",
    "modelling": "model", "pipelines": "pipeline", "services": "service",
    "microservices": "microservice", "systems": "system", "queries": "query",
    "databases": "database", "applications": "application", "teams": "team",
    "skills": "skill", "years": "year", "clusters": "cluster",
    "dashboards": "dashboard", "experiments": "experiment",
    "workflows": "workflow", "algorithms": "algorithm", "structures": "structure",
    "interfaces": "interface", "components": "component", "reports": "report",
    "reviews": "review", "vulnerabilities": "vulnerability", "alerts": "alert",
    "endpoints": "endpoint", "incidents": "incident", "interviews": "interview",
    "metrics": "metric", "requirements": "requirement", "stakeholders": "stakeholder",
}


PROTECTED_TECH_TERMS: Set[str] = {
    "kubernetes", "keras", "pandas", "postgres", "redis", "jenkins", "devops",
    "aws", "linux", "analytics", "statistics", "mathematics", "physics",
    "economics", "informatics", "nextjs", "nodejs", "reactjs", "express",
    "prometheus", "wireshark", "splunk", "ansible", "terraform",
}


def simple_lemmatize(token: str) -> str:
    """Deterministic rule-based + lookup lemmatiser for technical/recruitment text."""
    if token in PROTECTED_TECH_TERMS:
        return token
    if token in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[token]
    if len(token) > 4:
        if token.endswith("ies") and not token.endswith("eies"):
            return token[:-3] + "y"
        if token.endswith("ing") and len(token) > 5:
            stem = token[:-3]
            if len(stem) >= 3 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            return stem
        if token.endswith("ed") and len(token) > 4:
            stem = token[:-2]
            if len(stem) >= 3 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            return stem
        if token.endswith("s") and not token.endswith("ss") and not token.endswith("us"):
            return token[:-1]
    return token


def clean_and_tokenize(
    text: str,
    remove_stopwords: bool = True,
    keep_negations: bool = False,
    lemmatize: bool = True,
) -> List[str]:
    """Clean, normalise, tokenise, and optionally lemmatise text."""
    if not isinstance(text, str):
        return []
    text = text.lower()
    # Normalise UK/US spelling variants commonly seen in tech
    text = text.replace("visualisation", "visualization").replace("modelling", "modeling")
    # Preserve tech tokens like c++, c#, scikit-learn, ci/cd, a/b
    text = text.replace("c++", "cpp").replace("c#", "csharp")
    # Replace punctuation except hyphens/slashes inside words
    text = re.sub(r"[^a-z0-9\s\-/']", " ", text)
    raw_tokens = re.split(r"[\s/]+", text)

    tokens: List[str] = []
    for tok in raw_tokens:
        tok = tok.strip("-'")
        if not tok:
            continue
        if remove_stopwords and tok in STOPWORDS:
            if not (keep_negations and tok in NEGATION_WORDS):
                continue
        if lemmatize:
            tok = simple_lemmatize(tok)
        if len(tok) >= 1:
            tokens.append(tok)
    return tokens


def extract_sections(full_text: str) -> Dict[str, str]:
    """Parse structured sections (SUMMARY, SKILLS, EXPERIENCE, EDUCATION) from CV/JD text."""
    sections = {"summary": "", "skills": "", "experience": "", "education": ""}
    current = "summary"
    for line in full_text.splitlines():
        upper = line.strip().upper()
        matched = False
        for key in ("SUMMARY:", "TITLE:", "SKILLS:", "EXPERIENCE:", "EDUCATION:"):
            if upper.startswith(key):
                sec_name = "summary" if key == "TITLE:" else key[:-1].lower()
                sections[sec_name] = line.split(":", 1)[1].strip()
                current = sec_name
                matched = True
                break
        if not matched and line.strip():
            sections[current] = (sections[current] + " " + line.strip()).strip()
    return sections


def build_jd_cv_pairs(jds_df: pd.DataFrame, cvs_df: pd.DataFrame) -> pd.DataFrame:
    """Construct all (JD, CV) pairs with proxy binary shortlist label from job_family."""
    rows = []
    for _, jd in jds_df.iterrows():
        for _, cv in cvs_df.iterrows():
            label = int(jd["job_family"] == cv["job_family"])
            rows.append({
                "jd_id": jd["jd_id"],
                "candidate_id": cv["candidate_id"],
                "jd_family": jd["job_family"],
                "cv_family": cv["job_family"],
                "jd_text": jd["full_text"],
                "jd_skills": jd["skills_text"],
                "cv_text": cv["full_text"],
                "cv_skills": cv["skills_text"],
                "cv_experience": cv["experience_text"],
                "cv_education": cv["education_text"],
                "seniority": cv["seniority"],
                "years_experience": cv["years_experience"],
                "label": label,
            })
    return pd.DataFrame(rows)


def split_by_candidate(
    cvs_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Set[str]]]:
    """Split (JD, CV) pairs into train/val/test (60/20/20) by candidate_id to prevent leakage."""
    cand_ids = cvs_df["candidate_id"].tolist()
    families = cvs_df["job_family"].tolist()

    train_ids, temp_ids, _, temp_fam = train_test_split(
        cand_ids, families, test_size=0.40, stratify=families, random_state=seed
    )
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=0.50, stratify=temp_fam, random_state=seed
    )

    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    assert train_set.isdisjoint(val_set) and train_set.isdisjoint(test_set) and val_set.isdisjoint(test_set)

    train_df = pairs_df[pairs_df["candidate_id"].isin(train_set)].reset_index(drop=True)
    val_df = pairs_df[pairs_df["candidate_id"].isin(val_set)].reset_index(drop=True)
    test_df = pairs_df[pairs_df["candidate_id"].isin(test_set)].reset_index(drop=True)

    splits = {"train": train_set, "val": val_set, "test": test_set}
    return train_df, val_df, test_df, splits


def compute_corpus_stats(
    cvs_df: pd.DataFrame,
    jds_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Dict:
    """Compute C1 corpus statistics, vocabulary size, and class balance."""
    cv_tokens = [clean_and_tokenize(t) for t in cvs_df["full_text"]]
    jd_tokens = [clean_and_tokenize(t) for t in jds_df["full_text"]]
    vocab = set(tok for doc in (cv_tokens + jd_tokens) for tok in doc)

    return {
        "num_cvs": int(len(cvs_df)),
        "num_jds": int(len(jds_df)),
        "num_pairs_total": int(len(pairs_df)),
        "vocab_size": int(len(vocab)),
        "avg_cv_tokens": float(np.mean([len(d) for d in cv_tokens])),
        "avg_jd_tokens": float(np.mean([len(d) for d in jd_tokens])),
        "positive_rate_total": float(pairs_df["label"].mean()),
        "train_pairs": int(len(train_df)),
        "val_pairs": int(len(val_df)),
        "test_pairs": int(len(test_df)),
        "train_pos_rate": float(train_df["label"].mean()),
        "val_pos_rate": float(val_df["label"].mean()),
        "test_pos_rate": float(test_df["label"].mean()),
    }
