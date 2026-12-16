"""C8: Runnable CLI demo that takes a JD and outputs a ranked shortlist with explanations."""

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import DATA_DIR, RANDOM_SEED, set_all_seeds
from src.data_gen import generate_all_data
from src.nn_model import MLPClassifierWrapper
from src.preprocessing import (
    build_jd_cv_pairs,
    clean_and_tokenize,
    extract_sections,
    split_by_candidate,
)
from src.representations import (
    TfidfRepresentation,
    cosine_sim,
    embed_document_w2v,
    train_word2vec_models,
)
from src.skill_matcher import compute_cv_jd_skill_match
from src.svm_scratch import LinearSVMScratch


def main() -> None:
    parser = argparse.ArgumentParser(description="Job-Candidate Matching Engine (C8 Demo)")
    parser.add_argument("--jd-id", type=str, default="JD_01", help="Built-in JD ID (JD_01..JD_07)")
    parser.add_argument("--jd-file", type=str, default=None, help="Optional path to a custom JD text file")
    parser.add_argument("--jd-text", type=str, default=None, help="Optional raw JD text string")
    parser.add_argument("--top-k", type=int, default=10, help="Number of top candidates to display")
    parser.add_argument("--alpha", type=float, default=0.5, help="Fusion weight for semantic similarity")
    args = parser.parse_args()

    set_all_seeds(RANDOM_SEED)
    if not (DATA_DIR / "cvs.csv").exists():
        generate_all_data(DATA_DIR, RANDOM_SEED)

    cvs_df = pd.read_csv(DATA_DIR / "cvs.csv")
    jds_df = pd.read_csv(DATA_DIR / "jds.csv")

    # Resolve input JD
    if args.jd_text:
        jd_full = args.jd_text
        secs = extract_sections(jd_full)
        jd_skills = secs["skills"] or jd_full
        jd_label = "Custom JD (CLI)"
    elif args.jd_file:
        jd_full = Path(args.jd_file).read_text(encoding="utf-8")
        secs = extract_sections(jd_full)
        jd_skills = secs["skills"] or jd_full
        jd_label = f"Custom JD ({args.jd_file})"
    else:
        row = jds_df[jds_df["jd_id"] == args.jd_id]
        if row.empty:
            raise ValueError(f"Unknown --jd-id {args.jd_id}. Choose from {jds_df['jd_id'].tolist()}")
        r0 = row.iloc[0]
        jd_full = r0["full_text"]
        jd_skills = r0["skills_text"]
        jd_label = f"{r0['jd_id']} - {r0['title']} ({r0['job_family']})"

    # Prepare training split & representations
    pairs_df = build_jd_cv_pairs(jds_df, cvs_df)
    train_df, _, test_df, splits = split_by_candidate(cvs_df, pairs_df, RANDOM_SEED)

    train_cvs = cvs_df[cvs_df["candidate_id"].isin(splits["train"])].reset_index(drop=True)
    tfidf_rep = TfidfRepresentation(max_features=4000, ngram_range=(1, 2)).fit(
        train_cvs["full_text"].tolist() + jds_df["full_text"].tolist()
    )
    idf_map = tfidf_rep.get_idf_map()

    train_toks = [clean_and_tokenize(t) for t in train_cvs["full_text"]]
    w2v_model = train_word2vec_models(train_toks, seed=RANDOM_SEED)["sg_d100_w5"]

    # Build classifier training features
    def _pair_feats(df_in: pd.DataFrame) -> np.ndarray:
        cv_tfidf = tfidf_rep.transform(df_in["cv_text"].tolist())
        jd_tfidf = tfidf_rep.transform(df_in["jd_text"].tolist())
        rows = []
        for idx, (_, r) in enumerate(df_in.iterrows()):
            jv, _, _ = embed_document_w2v(clean_and_tokenize(r["jd_text"]), w2v_model, "tfidf", idf_map)
            cv, _, _ = embed_document_w2v(clean_and_tokenize(r["cv_text"]), w2v_model, "tfidf", idf_map)
            t_cos = cosine_sim(jd_tfidf[idx], cv_tfidf[idx])
            w_cos = cosine_sim(jv, cv)
            sm = compute_cv_jd_skill_match(r["jd_skills"], r["cv_skills"])
            rows.append(np.concatenate([
                jv, cv, np.array([t_cos, w_cos, sm["skill_match_score"], sm["exact_match_ratio"], float(r["years_experience"]) / 12.0], dtype=np.float32)
            ]))
        return np.vstack(rows).astype(np.float32)

    X_tr_raw = _pair_feats(train_df)
    y_tr = train_df["label"].values
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw)

    svm = LinearSVMScratch(lr=0.05, reg_lambda=0.01, epochs=60, seed=RANDOM_SEED).fit(X_tr, y_tr)
    nn_clf = MLPClassifierWrapper(hidden_dim=64, epochs=45, lr=1e-3, seed=RANDOM_SEED).fit(X_tr, y_tr)

    # Score all test-set candidates (unseen during training) against the input JD
    eval_cvs = cvs_df[cvs_df["candidate_id"].isin(splits["test"])].reset_index(drop=True)
    jd_tfidf_vec = tfidf_rep.transform([jd_full])[0]
    jd_w2v_vec, _, _ = embed_document_w2v(clean_and_tokenize(jd_full), w2v_model, "tfidf", idf_map)
    cv_tfidf_mat = tfidf_rep.transform(eval_cvs["full_text"].tolist())

    scored_rows = []
    for idx, (_, cv) in enumerate(eval_cvs.iterrows()):
        cv_w2v_vec, _, _ = embed_document_w2v(clean_and_tokenize(cv["full_text"]), w2v_model, "tfidf", idf_map)
        t_cos = cosine_sim(jd_tfidf_vec, cv_tfidf_mat[idx])
        w_cos = cosine_sim(jd_w2v_vec, cv_w2v_vec)
        sm = compute_cv_jd_skill_match(jd_skills, cv["skills_text"])
        feat = np.concatenate([
            jd_w2v_vec,
            cv_w2v_vec,
            np.array([t_cos, w_cos, sm["skill_match_score"], sm["exact_match_ratio"], float(cv["years_experience"]) / 12.0], dtype=np.float32),
        ]).reshape(1, -1)
        feat_s = scaler.transform(feat)
        nn_prob = float(nn_clf.predict_proba(feat_s)[0])
        svm_prob = float(svm.predict_proba_approx(feat_s)[0])
        fused = args.alpha * t_cos + (1.0 - args.alpha) * sm["skill_match_score"]

        scored_rows.append({
            "candidate_id": cv["candidate_id"],
            "job_family": cv["job_family"],
            "seniority": cv["seniority"],
            "fused_score": fused,
            "semantic_sim": t_cos,
            "skill_match": sm["skill_match_score"],
            "nn_prob": nn_prob,
            "svm_prob": svm_prob,
            "matched_skills": ", ".join(sm["matched_skills"][:5]),
            "missing_skills": ", ".join(sm["missing_skills"][:3]),
        })

    out_df = pd.DataFrame(scored_rows).sort_values("fused_score", ascending=False).head(args.top_k)
    print(f"\n=== Ranked Shortlist for: {jd_label} (Top {args.top_k} unseen test candidates) ===\n")
    for rank, (_, r) in enumerate(out_df.iterrows(), start=1):
        decision = "SHORTLIST" if r["nn_prob"] >= 0.5 else "HOLD"
        print(
            f"#{rank:02d} {r['candidate_id']} [{r['job_family']} | {r['seniority']}] -> {decision} "
            f"| Fused={r['fused_score']:.3f} (Sem={r['semantic_sim']:.3f}, Skill={r['skill_match']:.3f}, "
            f"NN_p={r['nn_prob']:.3f}, SVM_p={r['svm_prob']:.3f})"
        )
        print(f"     Matched: {r['matched_skills'] or 'None'} | Missing: {r['missing_skills'] or 'None'}")


if __name__ == "__main__":
    main()
