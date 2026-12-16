"""C3: Skill lexicon, string-similarity measures, variant canonicalisation, and evaluation."""

import re
from typing import Dict, List, Set, Tuple

import pandas as pd

# Canonical skill lexicon: maps surface variants/abbreviations -> canonical skill name
SKILL_ALIASES: Dict[str, str] = {
    "python": "python",
    "python3": "python",
    "py": "python",
    "scikit-learn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "sql": "sql",
    "mysql": "sql",
    "postgresql": "sql",
    "postgres": "sql",
    "postgress": "sql",
    "javascript": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "java": "java",
    "kubernetes": "kubernetes",
    "k8s": "kubernetes",
    "kubernets": "kubernetes",
    "tensorflow": "tensorflow",
    "tensor flow": "tensorflow",
    "tf": "tensorflow",
    "pytorch": "pytorch",
    "py torch": "pytorch",
    "machine learning": "machine learning",
    "ml": "machine learning",
    "natural language processing": "nlp",
    "nlp": "nlp",
    "ci/cd": "ci/cd",
    "continuous integration": "ci/cd",
    "aws": "aws",
    "amazon web services": "aws",
    "gcp": "gcp",
    "google cloud platform": "gcp",
    "azure": "azure",
    "microsoft azure": "azure",
    "html5": "html",
    "html": "html",
    "css3": "css",
    "css": "css",
    "react": "react",
    "react.js": "react",
    "reactjs": "react",
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "next.js": "nextjs",
    "nextjs": "nextjs",
    "tailwind css": "tailwind css",
    "tailwind": "tailwind css",
    "apache spark": "apache spark",
    "spark": "apache spark",
    "pyspark": "apache spark",
    "apache airflow": "airflow",
    "airflow": "airflow",
    "a/b testing": "a/b testing",
    "ab testing": "a/b testing",
    "ui/ux design": "ui/ux",
    "ui/ux": "ui/ux",
    "ui ux": "ui/ux",
    "infrastructure as code": "infrastructure as code",
    "iac": "infrastructure as code",
    "identity and access management": "iam",
    "iam": "iam",
    "security operations center": "soc",
    "soc": "soc",
    "product requirements document": "prd",
    "prd": "prd",
    "extract transform load": "etl",
    "etl": "etl",
    "elt": "elt",
    "key performance indicators": "kpis",
    "kpis": "kpis",
    "kpi": "kpis",
    "objectives and key results": "okrs",
    "okrs": "okrs",
    "okr": "okrs",
    "incident response": "incident response",
    "ir": "incident response",
    "penetration testing": "penetration testing",
    "pentesting": "penetration testing",
    "rest api": "rest api",
    "restful api": "rest api",
    "spring boot": "spring boot",
    "springboot": "spring boot",
    "scrum": "scrum",
    "scrum master": "scrum",
    "agile": "agile",
    "agile methodology": "agile",
    "accessibility": "accessibility",
    "wcag": "accessibility",
    "wcag accessibility": "accessibility",
    "vulnerability assessment": "vulnerability assessment",
    "vulnerability scanning": "vulnerability assessment",
}

# Explicit disjoint pairs that must NEVER match despite surface similarity
DISJOINT_SKILL_PAIRS: Set[frozenset] = {
    frozenset({"java", "javascript"}),
    frozenset({"sql", "nosql"}),
    frozenset({"c", "c++"}),
    frozenset({"c++", "c#"}),
    frozenset({"r", "ruby"}),
    frozenset({"go", "django"}),
    frozenset({"git", "github"}),
    frozenset({"react", "react native"}),
    frozenset({"etl", "elt"}),
    frozenset({"rust", "ruby"}),
    frozenset({"dart", "spark"}),
    frozenset({"graphql", "postgresql"}),
}


def normalise_skill(raw: str) -> str:
    """Normalise skill string (lowercase, strip punctuation/extra whitespace, UK->US spelling)."""
    s = raw.strip().lower()
    s = s.replace("visualisation", "visualization").replace("modelling", "modeling").replace("prioritisation", "prioritization")
    s = re.sub(r"\s+", " ", s)
    return s


def canonicalise_skill(raw: str) -> str:
    """Map a raw skill mention to its canonical form if known in SKILL_ALIASES."""
    norm = normalise_skill(raw)
    return SKILL_ALIASES.get(norm, norm)


def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance via dynamic programming."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def levenshtein_ratio(a: str, b: str) -> float:
    """Normalised Levenshtein similarity ratio in [0, 1]."""
    a_n, b_n = normalise_skill(a), normalise_skill(b)
    max_len = max(len(a_n), len(b_n))
    if max_len == 0:
        return 1.0
    dist = levenshtein_distance(a_n, b_n)
    return 1.0 - (dist / max_len)


def char_trigram_jaccard(a: str, b: str) -> float:
    """Jaccard similarity over character trigrams (padded with spaces)."""
    a_n, b_n = f" {normalise_skill(a)} ", f" {normalise_skill(b)} "
    if len(a_n) < 3 or len(b_n) < 3:
        return 1.0 if a_n == b_n else 0.0
    tri_a = {a_n[i:i + 3] for i in range(len(a_n) - 2)}
    tri_b = {b_n[i:i + 3] for i in range(len(b_n) - 2)}
    union = tri_a | tri_b
    return (len(tri_a & tri_b) / len(union)) if union else 0.0


def token_set_ratio(a: str, b: str) -> float:
    """Token-set overlap + Levenshtein blend for multi-word skills."""
    toks_a = set(re.findall(r"[a-z0-9\+\#]+", normalise_skill(a)))
    toks_b = set(re.findall(r"[a-z0-9\+\#]+", normalise_skill(b)))
    if not toks_a or not toks_b:
        return 0.0
    inter = toks_a & toks_b
    union = toks_a | toks_b
    jaccard = len(inter) / len(union)
    # Also compute ordered string similarity on sorted shared vs full strings
    s_inter = " ".join(sorted(inter))
    s_a = " ".join(sorted(toks_a))
    s_b = " ".join(sorted(toks_b))
    if inter:
        return max(jaccard, 0.5 * jaccard + 0.5 * max(levenshtein_ratio(s_inter, s_a), levenshtein_ratio(s_inter, s_b)))
    return jaccard


def match_skill_pair(
    skill_a: str,
    skill_b: str,
    lev_threshold: float = 0.78,
    tri_threshold: float = 0.50,
    tok_threshold: float = 0.72,
) -> Tuple[bool, float, str]:
    """Decide whether two skill strings refer to the same skill.

    Returns:
        (is_match, similarity_score, match_reason)
    """
    na, nb = normalise_skill(skill_a), normalise_skill(skill_b)
    if frozenset({na, nb}) in DISJOINT_SKILL_PAIRS:
        return False, 0.0, "disjoint_guard"

    ca, cb = canonicalise_skill(skill_a), canonicalise_skill(skill_b)
    if frozenset({ca, cb}) in DISJOINT_SKILL_PAIRS:
        return False, 0.0, "disjoint_guard"

    if ca == cb:
        return True, 1.0, "canonical_exact"

    # Guard against short-token false positives (e.g. 'py' vs 'r', 'ts' vs 'tf')
    if min(len(na), len(nb)) <= 3:
        return False, 0.0, "short_token_non_exact"

    lev = levenshtein_ratio(na, nb)
    tri = char_trigram_jaccard(na, nb)
    tok = token_set_ratio(na, nb)
    combined = 0.45 * lev + 0.30 * tri + 0.25 * tok

    if lev >= lev_threshold or tri >= tri_threshold or tok >= tok_threshold:
        return True, float(combined), "string_similarity"
    return False, float(combined), "below_threshold"


def parse_skill_list(skills_text: str) -> List[str]:
    """Split comma-separated skill text into clean skill phrases."""
    if not isinstance(skills_text, str):
        return []
    return [s.strip() for s in skills_text.split(",") if s.strip()]


def compute_cv_jd_skill_match(jd_skills_text: str, cv_skills_text: str) -> Dict:
    """Compute skill-match score and matched/missing skills between a JD and a CV."""
    jd_skills = parse_skill_list(jd_skills_text)
    cv_skills = parse_skill_list(cv_skills_text)
    if not jd_skills:
        return {
            "skill_match_score": 0.0,
            "exact_match_ratio": 0.0,
            "num_jd_skills": 0,
            "num_matched_skills": 0,
            "matched_skills": [],
            "missing_skills": [],
        }

    matched = []
    missing = []
    exact_hits = 0

    for j_skill in jd_skills:
        best_match = False
        best_reason = ""
        for c_skill in cv_skills:
            is_m, _, reason = match_skill_pair(j_skill, c_skill)
            if is_m:
                best_match = True
                best_reason = reason
                if reason == "canonical_exact":
                    break
        if best_match:
            matched.append(j_skill)
            if best_reason == "canonical_exact":
                exact_hits += 1
        else:
            missing.append(j_skill)

    n_jd = len(jd_skills)
    return {
        "skill_match_score": float(len(matched) / n_jd),
        "exact_match_ratio": float(exact_hits / n_jd),
        "num_jd_skills": n_jd,
        "num_matched_skills": len(matched),
        "matched_skills": matched,
        "missing_skills": missing,
    }


def evaluate_skill_matcher(pairs_df: pd.DataFrame) -> Dict:
    """Evaluate pure string-similarity baselines and the hybrid canonical matcher on 120 pairs."""
    y_true = pairs_df["label"].values

    def _metrics(y_pred):
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}

    lev_preds = (pairs_df.apply(lambda r: levenshtein_ratio(r["skill_a"], r["skill_b"]) >= 0.72, axis=1)).astype(int).values
    tri_preds = (pairs_df.apply(lambda r: char_trigram_jaccard(r["skill_a"], r["skill_b"]) >= 0.45, axis=1)).astype(int).values
    tok_preds = (pairs_df.apply(lambda r: token_set_ratio(r["skill_a"], r["skill_b"]) >= 0.70, axis=1)).astype(int).values

    hybrid_results = pairs_df.apply(lambda r: match_skill_pair(r["skill_a"], r["skill_b"]), axis=1)
    hybrid_preds = hybrid_results.apply(lambda x: int(x[0])).values
    hybrid_reasons = hybrid_results.apply(lambda x: x[2]).values

    # Collect failure cases from both pure Levenshtein and our hybrid matcher
    df_eval = pairs_df.copy()
    df_eval["lev_pred"] = lev_preds
    df_eval["tri_pred"] = tri_preds
    df_eval["hybrid_pred"] = hybrid_preds
    df_eval["hybrid_reason"] = hybrid_reasons

    hybrid_failures = df_eval[df_eval["hybrid_pred"] != df_eval["label"]].to_dict(orient="records")
    lev_failures = df_eval[df_eval["lev_pred"] != df_eval["label"]].head(10).to_dict(orient="records")

    return {
        "levenshtein_only": _metrics(lev_preds),
        "trigram_jaccard_only": _metrics(tri_preds),
        "token_set_only": _metrics(tok_preds),
        "hybrid_canonical_matcher": _metrics(hybrid_preds),
        "hybrid_failures": hybrid_failures,
        "levenshtein_sample_failures": lev_failures,
    }
