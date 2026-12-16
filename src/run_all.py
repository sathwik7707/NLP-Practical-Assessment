"""End-to-end reproducible pipeline runner for C1-C7."""

import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from .config import DATA_DIR, FIGURES_DIR, OUTPUT_DIR, RANDOM_SEED, set_all_seeds
from .data_gen import generate_all_data
from .nn_model import MLPClassifierWrapper, compare_svm_vs_nn_scaling
from .preprocessing import (
    build_jd_cv_pairs,
    clean_and_tokenize,
    compute_corpus_stats,
    split_by_candidate,
)
from .ranking import evaluate_ranking, topk_error_analysis, tune_fusion_weight
from .representations import (
    TfidfRepresentation,
    cosine_sim,
    embed_corpus_w2v,
    nearest_neighbour_sanity_checks,
    train_word2vec_models,
)
from .sentiment import run_sentiment_experiments
from .skill_matcher import compute_cv_jd_skill_match, evaluate_skill_matcher
from .svm_scratch import (
    LinearSVMScratch,
    benchmark_against_sklearn,
    run_svm_diagnostics,
    tune_svm_hyperparams,
)


def _compute_pair_cosine_scores(
    pairs_df: pd.DataFrame,
    jd_vec_map: Dict[str, np.ndarray],
    cv_vec_map: Dict[str, np.ndarray],
) -> np.ndarray:
    scores = [
        cosine_sim(jd_vec_map[r["jd_id"]], cv_vec_map[r["candidate_id"]])
        for _, r in pairs_df.iterrows()
    ]
    return np.array(scores, dtype=np.float32)


def _build_classifier_features(
    pairs_df: pd.DataFrame,
    jd_w2v_map: Dict[str, np.ndarray],
    cv_w2v_map: Dict[str, np.ndarray],
    tfidf_col: str,
    w2v_col: str,
) -> np.ndarray:
    """Build identical feature matrix for C5 SVM and C6 NN:
    [jd_w2v (100), cv_w2v (100), tfidf_cos, w2v_cos, skill_match, exact_match, years_exp_norm].
    """
    rows = []
    for _, r in pairs_df.iterrows():
        jv = jd_w2v_map[r["jd_id"]]
        cv = cv_w2v_map[r["candidate_id"]]
        eng = np.array([
            float(r[tfidf_col]),
            float(r[w2v_col]),
            float(r["skill_match_score"]),
            float(r["exact_match_ratio"]),
            float(r["years_experience"]) / 12.0,
        ], dtype=np.float32)
        rows.append(np.concatenate([jv, cv, eng]))
    return np.vstack(rows).astype(np.float32)


def _plot_ranking_comparison(ranking_results: Dict[str, Dict[str, float]], out_path: Path) -> None:
    configs = list(ranking_results.keys())
    metrics = ["P@10", "MAP", "NDCG@10", "MRR"]
    x = np.arange(len(configs))
    width = 0.18

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, m in enumerate(metrics):
        vals = [ranking_results[c][m] for c in configs]
        ax.bar(x + (i - 1.5) * width, vals, width, label=m)

    ax.set_ylabel("Score")
    ax.set_title("C4 Test-Set Document Ranking Performance Across Configurations")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.legend(ncol=4, loc="upper center", frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_svm_and_nn_curves(
    svm_histories: Dict[str, List[float]],
    nn_train_loss: List[float],
    nn_val_loss: List[float],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))

    # Left: C5 SVM diagnostics
    ax = axes[0]
    styles = {
        "tuned": ("Tuned (lr=0.05, lam=0.01)", "-", "tab:blue"),
        "lr_too_high": ("LR too high (2.5)", "--", "tab:red"),
        "lr_too_low": ("LR too low (1e-4)", ":", "tab:orange"),
        "lambda_zero": ("No reg (lam=0)", "-.", "tab:green"),
        "lambda_large": ("Large reg (lam=5.0)", "--", "tab:purple"),
    }
    for key, (label, ls, col) in styles.items():
        if key in svm_histories:
            vals = np.clip(svm_histories[key], 0.0, 15.0)
            ax.plot(vals, linestyle=ls, color=col, label=label, linewidth=1.6)
    ax.set_title("C5 Linear SVM Hinge Loss Diagnostics")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Regularised Hinge Loss (clipped at 15)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)

    # Right: C6 NN learning curves
    ax2 = axes[1]
    ax2.plot(nn_train_loss, label="Train BCE Loss", color="tab:blue", linewidth=1.8)
    ax2.plot(nn_val_loss, label="Val BCE Loss", color="tab:orange", linestyle="--", linewidth=1.8)
    ax2.set_title("C6 Two-Layer MLP Learning Curves")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Weighted BCE Loss")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_sentiment_cms(sent_models: Dict[str, Dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.8))
    order = ["svm_tfidf", "nn_tfidf", "svm_word2vec", "nn_word2vec"]
    titles = ["SVM + TF-IDF", "NN + TF-IDF", "SVM + W2V", "NN + W2V"]

    for ax, key, title in zip(axes, order, titles):
        cm = np.array(sent_models[key]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                        color="white" if cm[r, c] > cm.max() * 0.55 else "black", fontsize=10)
        ax.set_title(f"{title}\nF1={sent_models[key]['macro_f1']:.3f}", fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Neg", "Pos"], fontsize=8)
        ax.set_yticklabels(["Neg", "Pos"], fontsize=8)
        ax.set_xlabel("Predicted", fontsize=8)
        if key == "svm_tfidf":
            ax.set_ylabel("True", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_pipeline() -> Dict:
    set_all_seeds(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 0. Generate synthetic data
    generate_all_data(DATA_DIR, RANDOM_SEED)
    cvs_df = pd.read_csv(DATA_DIR / "cvs.csv")
    jds_df = pd.read_csv(DATA_DIR / "jds.csv")
    fb_df = pd.read_csv(DATA_DIR / "feedback.csv")
    skill_pairs_df = pd.read_csv(DATA_DIR / "skill_pairs_labelled.csv")

    # C1: Pairs and leak-free candidate-level split
    pairs_df = build_jd_cv_pairs(jds_df, cvs_df)
    train_df, val_df, test_df, splits = split_by_candidate(cvs_df, pairs_df, RANDOM_SEED)
    c1_stats = compute_corpus_stats(cvs_df, jds_df, pairs_df, train_df, val_df, test_df)

    # C2: Representations (fit only on training candidates' CVs + JDs to avoid leakage)
    train_cvs = cvs_df[cvs_df["candidate_id"].isin(splits["train"])].reset_index(drop=True)
    train_texts = train_cvs["full_text"].tolist() + jds_df["full_text"].tolist()
    tfidf_rep = TfidfRepresentation(max_features=4000, ngram_range=(1, 2)).fit(train_texts)
    idf_map = tfidf_rep.get_idf_map()

    cv_tfidf_mat = tfidf_rep.transform(cvs_df["full_text"].tolist())
    jd_tfidf_mat = tfidf_rep.transform(jds_df["full_text"].tolist())
    cv_tfidf_map = {cid: cv_tfidf_mat[i] for i, cid in enumerate(cvs_df["candidate_id"])}
    jd_tfidf_map = {jid: jd_tfidf_mat[i] for i, jid in enumerate(jds_df["jd_id"])}

    train_cv_toks = [clean_and_tokenize(t) for t in train_cvs["full_text"]]
    w2v_models = train_word2vec_models(train_cv_toks, seed=RANDOM_SEED)
    nn_checks = nearest_neighbour_sanity_checks(w2v_models)

    all_cv_toks = [clean_and_tokenize(t) for t in cvs_df["full_text"]]
    all_jd_toks = [clean_and_tokenize(t) for t in jds_df["full_text"]]

    # Evaluate all Word2Vec configs on validation retrieval
    c2_downstream = {}
    w2v_pair_maps = {}
    for m_name, m_obj in w2v_models.items():
        for pool in ["mean", "tfidf"]:
            cfg_key = f"{m_name}_{pool}"
            cv_mat, cv_oov = embed_corpus_w2v(all_cv_toks, m_obj, pooling=pool, idf_map=idf_map)
            jd_mat, jd_oov = embed_corpus_w2v(all_jd_toks, m_obj, pooling=pool, idf_map=idf_map)
            cv_map = {cid: cv_mat[i] for i, cid in enumerate(cvs_df["candidate_id"])}
            jd_map = {jid: jd_mat[i] for i, jid in enumerate(jds_df["jd_id"])}
            w2v_pair_maps[cfg_key] = (jd_map, cv_map)

            val_scores = _compute_pair_cosine_scores(val_df, jd_map, cv_map)
            tmp_val = val_df.copy()
            tmp_val["score"] = val_scores
            ir = evaluate_ranking(tmp_val, "score")
            c2_downstream[cfg_key] = {
                **ir,
                "cv_oov_rate": float(cv_oov),
                "jd_oov_rate": float(jd_oov),
            }

    # Select best Word2Vec config on validation NDCG@10 (prefer sg_d100_w5_tfidf if tied)
    best_w2v_key = max(
        c2_downstream.keys(),
        key=lambda k: (c2_downstream[k]["NDCG@10"], c2_downstream[k]["MAP"], 1 if "sg_d100_w5_tfidf" in k else 0),
    )
    best_jd_w2v_map, best_cv_w2v_map = w2v_pair_maps[best_w2v_key]

    # C3: Skill matching evaluation + pair scores
    c3_eval = evaluate_skill_matcher(skill_pairs_df)
    for df_part in (train_df, val_df, test_df):
        sm_res = [
            compute_cv_jd_skill_match(r["jd_skills"], r["cv_skills"])
            for _, r in df_part.iterrows()
        ]
        df_part["skill_match_score"] = [x["skill_match_score"] for x in sm_res]
        df_part["exact_match_ratio"] = [x["exact_match_ratio"] for x in sm_res]
        df_part["tfidf_cos"] = _compute_pair_cosine_scores(df_part, jd_tfidf_map, cv_tfidf_map)
        df_part["w2v_cos"] = _compute_pair_cosine_scores(df_part, best_jd_w2v_map, best_cv_w2v_map)

    # C4: Document ranking & fusion
    best_alpha, fusion_curve = tune_fusion_weight(val_df, sem_col="tfidf_cos", skill_col="skill_match_score")
    for df_part in (train_df, val_df, test_df):
        df_part["fused_score"] = best_alpha * df_part["tfidf_cos"] + (1.0 - best_alpha) * df_part["skill_match_score"]
        df_part["sem_score"] = df_part["tfidf_cos"]

    # Also evaluate W2V mean-pooled for comparison
    w2v_mean_key = best_w2v_key.replace("_tfidf", "_mean") if "_tfidf" in best_w2v_key else best_w2v_key
    jd_w2v_mean_map, cv_w2v_mean_map = w2v_pair_maps[w2v_mean_key]
    test_df["w2v_mean_cos"] = _compute_pair_cosine_scores(test_df, jd_w2v_mean_map, cv_w2v_mean_map)

    c4_test_comparison = {
        "TF-IDF only": evaluate_ranking(test_df, "tfidf_cos"),
        "W2V (mean)": evaluate_ranking(test_df, "w2v_mean_cos"),
        "W2V (TF-IDF wt)": evaluate_ranking(test_df, "w2v_cos"),
        "Skill-match only": evaluate_ranking(test_df, "skill_match_score"),
        f"Fused (a={best_alpha:.1f})": evaluate_ranking(test_df, "fused_score"),
    }
    c4_error_analysis = topk_error_analysis(test_df, "fused_score", ["JD_01", "JD_06"], k=10)
    c4_skill_only_error_analysis = topk_error_analysis(test_df, "skill_match_score", ["JD_01", "JD_06"], k=10)

    # C5 & C6: Shortlist Classification (SVM from scratch vs 2-Layer NN)
    X_tr_raw = _build_classifier_features(train_df, best_jd_w2v_map, best_cv_w2v_map, "tfidf_cos", "w2v_cos")
    X_va_raw = _build_classifier_features(val_df, best_jd_w2v_map, best_cv_w2v_map, "tfidf_cos", "w2v_cos")
    X_te_raw = _build_classifier_features(test_df, best_jd_w2v_map, best_cv_w2v_map, "tfidf_cos", "w2v_cos")
    y_tr = train_df["label"].values
    y_va = val_df["label"].values
    y_te = test_df["label"].values

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw)
    X_va = scaler.transform(X_va_raw)
    X_te = scaler.transform(X_te_raw)

    best_svm_cfg, svm_grid = tune_svm_hyperparams(X_tr, y_tr, X_va, y_va, seed=RANDOM_SEED)
    svm_diag = run_svm_diagnostics(X_tr, y_tr, X_va, y_va, best_svm_cfg, seed=RANDOM_SEED)
    svm_bench = benchmark_against_sklearn(X_tr, y_tr, X_te, y_te, best_svm_cfg, seed=RANDOM_SEED)

    # C6 NN training on scaled features
    nn_clf = MLPClassifierWrapper(hidden_dim=64, dropout=0.2, lr=1e-3, weight_decay=1e-4, epochs=45, seed=RANDOM_SEED)
    nn_clf.fit(X_tr, y_tr, X_va, y_va)
    nn_test_preds = nn_clf.predict(X_te)
    nn_test_metrics = {
        "accuracy": float(accuracy_score(y_te, nn_test_preds)),
        "macro_f1": float(f1_score(y_te, nn_test_preds, average="macro", zero_division=0)),
        "train_time_s": float(nn_clf.train_time_s),
        "final_train_loss": float(nn_clf.train_loss_history[-1]),
        "final_val_loss": float(nn_clf.val_loss_history[-1]),
    }

    scaling_cmp = compare_svm_vs_nn_scaling(
        X_tr_raw, y_tr, X_te_raw, y_te, X_tr, X_te, LinearSVMScratch, best_svm_cfg, seed=RANDOM_SEED
    )

    # C7: Sentiment analysis
    c7_results = run_sentiment_experiments(fb_df, seed=RANDOM_SEED)

    # Generate figures
    _plot_ranking_comparison(c4_test_comparison, FIGURES_DIR / "fig1_ranking_comparison.png")
    _plot_svm_and_nn_curves(
        svm_diag["loss_histories"],
        nn_clf.train_loss_history,
        nn_clf.val_loss_history,
        FIGURES_DIR / "fig2_svm_nn_curves.png",
    )
    _plot_sentiment_cms(c7_results["models"], FIGURES_DIR / "fig3_sentiment_cms.png")

    all_results = {
        "seed": RANDOM_SEED,
        "c1_stats": c1_stats,
        "c2_best_w2v": best_w2v_key,
        "c2_downstream_val": c2_downstream,
        "c2_nn_checks": nn_checks,
        "c3_skill_eval": c3_eval,
        "c4_best_alpha": best_alpha,
        "c4_fusion_curve": fusion_curve,
        "c4_test_comparison": c4_test_comparison,
        "c4_error_analysis": c4_error_analysis,
        "c4_skill_only_error_analysis": c4_skill_only_error_analysis,
        "c5_best_cfg": best_svm_cfg,
        "c5_diagnostics_val": svm_diag["val_metrics"],
        "c5_sklearn_benchmark": svm_bench,
        "c6_nn_test": nn_test_metrics,
        "c6_scaling_comparison": scaling_cmp,
        "c7_sentiment": c7_results,
    }

    with open(OUTPUT_DIR / "results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    return all_results


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = run_pipeline()
    elapsed = time.perf_counter() - t0
    print(f"Pipeline completed in {elapsed:.2f}s. Results saved to {OUTPUT_DIR / 'results.json'}")
