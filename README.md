# Job–Candidate Matching Engine (NLP Practical Assessment)

End-to-end, reproducible NLP pipeline for automated first-pass CV screening, skill matching, candidate ranking, shortlist classification (from-scratch Linear SVM & PyTorch 2-layer MLP), and candidate-feedback sentiment flagging — built without pre-trained transformers or LLM embeddings.

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── decision_log.md          # C9: Dated working decision log
├── rank.py                  # C8: Runnable CLI demo for JD -> ranked shortlist
├── data/                    # Generated synthetic & anonymised datasets (seed=42)
├── outputs/
│   ├── results.json         # All C1–C7 metrics & diagnostics
│   └── figures/             # Generated matplotlib plots for report
├── report/
│   ├── report.html          # Source HTML for PDF report
│   └── report.pdf           # C9: Final report (<= 5 pages + appendix)
└── src/
    ├── config.py            # Fixed seeds (RANDOM_SEED=42) & paths
    ├── data_gen.py          # Synthetic corpus: 420 CVs, 7 JDs, 400 feedback, 120 skill pairs
    ├── preprocessing.py     # C1: Cleaning, lemmatisation, section parsing, candidate-level split
    ├── representations.py   # C2: TF-IDF & gensim Word2Vec (CBOW/SG, dims, windows, OOV)
    ├── skill_matcher.py     # C3: Lexicon + Levenshtein, trigram Jaccard, token-set ratio
    ├── ranking.py           # C4: Cosine ranking, alpha fusion, P@k, R@k, MAP, NDCG@10, MRR
    ├── svm_scratch.py       # C5: Mini-batch subgradient Linear SVM (hinge + L2) from scratch
    ├── nn_model.py          # C6: PyTorch 2-layer MLP + scaling sensitivity comparison
    ├── sentiment.py         # C7: Feedback sentiment (SVM vs MLP on TF-IDF & Word2Vec)
    └── run_all.py           # Reproduces all C1–C7 experiments, tables, and figures
```

## Quickstart (Reproducing All Results)

```bash
pip install -r requirements.txt

# 1. Run full end-to-end pipeline (generates data, runs C1-C7, saves outputs/results.json & figures)
python3 -m src.run_all

# 2. Run the interactive CLI ranker on a JD (unseen test candidates)
python3 rank.py --jd-id JD_01 --top-k 5
python3 rank.py --jd-id JD_06 --top-k 10 --alpha 0.6
```

## Reproducibility

All random seeds (`random`, `numpy`, `torch`, `gensim`, `sklearn`) are fixed to `42` in `src/config.py`, and Word2Vec is trained with `workers=1` for deterministic execution.
