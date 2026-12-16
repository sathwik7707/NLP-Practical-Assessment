# Decision Log — Job–Candidate Matching Engine

**Format:** Working chronological log of experiments, failures, and design changes.

---

### 2026-12-16 — Initial Data & Environment Setup
- **Tried:** Checked local environment for `nltk` corpora (`punkt`, `wordnet`, `stopwords`) and `seaborn`.
- **What failed:** Offline environment had no downloaded NLTK corpora and `seaborn` was not installed. Calling `nltk.word_tokenize` or `WordNetLemmatizer` would fail on a clean offline machine.
- **Decision / Change:** Replaced runtime NLTK corpus downloads with a deterministic, dependency-free tokeniser, curated stopword list (`STOPWORDS` + `NEGATION_WORDS`), and rule-based + irregular-lookup lemmatiser in `src/preprocessing.py`. Removed `seaborn` from `requirements.txt` and used `matplotlib` directly for all plots.

### 2026-12-16 — C1: Candidate-Level Split & Pandas Arrow Compatibility
- **Tried:** Splitting `(JD, CV)` pairs using `train_test_split` on `.values` from Pandas DataFrames.
- **What failed:** `TypeError: only integer scalar arrays can be converted to a scalar index` because Pandas 3.1 uses PyArrow-backed string arrays by default. Also, splitting by pair would leak the same candidate across train and test.
- **Decision / Change:** Switched to `.tolist()` / `.to_numpy()` for `train_test_split`, and enforced a strict stratified split on `candidate_id` (60% train = 252, 20% val = 84, 20% test = 84) with `assert train_set.isdisjoint(val_set)` in `split_by_candidate()`.

### 2026-12-16 — C1/C2: Lemmatiser Over-Stripping Technical Nouns
- **Tried:** Running `simple_lemmatize()` with a generic trailing-`s` rule on CV/JD tokens, then running Word2Vec nearest-neighbour sanity checks for `"kubernetes"`.
- **What failed:** `"kubernetes"` was stripped to `"kubernete"` (and `"keras"` to `"kera"`), causing `"kubernetes"` to return `[]` (OOV) in Word2Vec nearest-neighbour checks!
- **Decision / Change:** Added `PROTECTED_TECH_TERMS` (`kubernetes`, `keras`, `pandas`, `postgres`, `redis`, `jenkins`, `devops`, `aws`, `linux`, etc.) in `src/preprocessing.py`. Re-ran pipeline: `"kubernetes"` now resolves cleanly with neighbours `['cluster', 'auto-scal', 'manage', 'go', 'cd']`.

### 2026-12-16 — C3: Pure String Similarity vs Lexical Traps & Abbreviations
- **Tried:** Matching the 120 hand-labelled skill pairs using Levenshtein ratio alone (`>= 0.72`), char-trigram Jaccard alone (`>= 0.45`), and token-set ratio alone (`>= 0.70`).
- **What failed:** Pure string similarity achieved high precision (0.938–1.000) but poor recall (0.250–0.433): it missed short abbreviations (`Python`/`Py`, `Kubernetes`/`K8s`, `scikit-learn`/`sklearn`) and SQL dialects (`SQL`/`MySQL`), while lowering thresholds risks false positives on lexical traps (`Java`/`JavaScript`, `ETL`/`ELT`).
- **Decision / Change:** Implemented a hybrid canonical matcher (`match_skill_pair` in `src/skill_matcher.py`) combining a curated `SKILL_ALIASES` dictionary, explicit `DISJOINT_SKILL_PAIRS` guards, a short-token guard (`len <= 3`), and a weighted blend of Levenshtein + trigram Jaccard + token-set ratio. Recall improved from 0.433 to 1.000 on the 120-pair benchmark.

### 2026-12-16 — C4: Skill-Only vs Fused Semantic+Skill Ranking
- **Tried:** Ranking test CVs using `skill_match_score` alone.
- **What failed:** On `JD_06` (Data Engineering), two Data Science CVs (`CAND_0042`, `CAND_0041`) ranked #9 and #10 due to cross-family skill overlap (`Python`, `SQL`, `Apache Spark`, `PostgreSQL`, `skill_score=0.4667`), dropping `P@10` to 0.9714 and `NDCG@10` to 0.9814.
- **Decision / Change:** Tuned linear fusion `alpha * tfidf_cos + (1 - alpha) * skill_match_score` on validation set, selecting `alpha = 0.6`. Fused ranking demoted those false positives out of top-10 (achieving `P@10 = 1.0`, `NDCG@10 = 1.0`, `MAP = 0.9967`).

### 2026-12-16 — C5/C6: Class Imbalance & Feature Scaling Sensitivity
- **Tried:** Training the from-scratch Linear SVM on unscaled features (`X_tr_raw`) vs `StandardScaler` features (`X_tr`), and testing extreme hyperparameters (`lr=2.5`, `lr=1e-4`, `lambda=0`, `lambda=5.0`).
- **What failed:** Unscaled features reduced scratch SVM test macro-F1 from 0.9965 to 0.9698 (because `years_experience_norm` and cosine/skill scores had different variance than 100-d Word2Vec coordinates). `lr=2.5` caused weight norm explosion (`||w|| = 7.09`) and oscillating loss; `lr=1e-4` underfit (`val_macro_f1 = 0.7241`); `lambda=5.0` over-regularised (`||w|| = 0.33`, `val_macro_f1 = 0.9730`).
- **Decision / Change:** Standardised all features with `StandardScaler` fit on `train` only, used `class_weight="balanced"` (and `pos_weight = n_neg/n_pos` in PyTorch `BCEWithLogitsLoss`) to handle the 14.3% positive class rate, and selected `lr=0.01, reg_lambda=0.001, epochs=40`.

### 2026-12-16 — C7: Negation Preservation in Short-Text Sentiment
- **Tried:** Standard stopword removal for sentiment texts.
- **What risk was identified:** Standard stopword lists strip `"not"`, `"no"`, `"never"`, `"wasn't"`, flipping `"not bad at all"` or `"not worth the time"` into opposite polarity.
- **Decision / Change:** Added `keep_negations=True` and `(1, 2)`-grams in `TfidfVectorizer` for C7 (`src/sentiment.py`). TF-IDF bigrams with SVM/NN achieved `1.000` macro-F1 on the 100-text test set, outperforming mean-pooled Word2Vec (`0.955` SVM, `0.988` NN), which loses word-order negation cues during averaging.
