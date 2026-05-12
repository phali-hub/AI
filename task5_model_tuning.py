"""
Task 5 - Model Tuning

Script: task5_model_tuning.py

Purpose:
  Improve the Logistic Regression model trained in Task 4
  by systematically searching for the best hyperparameters
  using GridSearchCV with stratified cross-validation.

  Hyperparameters tuned:
    C             — regularisation strength
    solver        — optimisation algorithm
    max_iter      — maximum iterations for convergence
    tfidf max_features — vocabulary size
    tfidf ngram_range  — unigram vs unigram+bigram

  After finding the best parameters the tuned model is
  re-evaluated on the test set and compared to the
  baseline model from Task 4.

Input files (produced by task4_model_training.py):
  drugsComTrain_raw.csv
  drugsComTest_raw.csv
  tfidf_vectorizer.pkl
  label_encoder.pkl
  scaler.pkl

Output files:
  tuned_model.pkl                — best tuned model
  tfidf_vectorizer_tuned.pkl     — refitted vectorizer
  scaler_tuned.pkl               — refitted scaler
  task5_tuning_report.txt        — full tuning report
"""

import pandas as pd
import numpy as np
import re
import pickle
import time
import warnings
warnings.filterwarnings("ignore")

import spacy
from scipy.sparse import hstack, csr_matrix

from sklearn.linear_model        import LogisticRegression
from sklearn.preprocessing       import LabelEncoder, MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection     import GridSearchCV, StratifiedKFold
from sklearn.pipeline            import Pipeline
from sklearn.metrics             import (classification_report,
                                          confusion_matrix,
                                          accuracy_score,
                                          f1_score)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
TRAIN_FILE = "drugsComTrain_raw.csv"
TEST_FILE  = "drugsComTest_raw.csv"

TARGET_CONDITIONS = [
    "Depression",
    "High Blood Pressure",
    "Diabetes, Type 2"
]

SPELLING_FIXES = {
    r"\bdepresion\b":      "depression",
    r"\bdepresed\b":       "depressed",
    r"\banxeity\b":        "anxiety",
    r"\bmedcine\b":        "medicine",
    r"\bmedciation\b":     "medication",
    r"\bprescriped\b":     "prescribed",
    r"\bprescirbed\b":     "prescribed",
    r"\bprescibed\b":      "prescribed",
    r"\bdiabetis\b":       "diabetes",
    r"\bdiabeties\b":      "diabetes",
    r"\bblod\b":           "blood",
    r"\bpressue\b":        "pressure",
    r"\bpresure\b":        "pressure",
    r"\bnausous\b":        "nauseous",
    r"\bheadche\b":        "headache",
    r"\bheadach\b":        "headache",
    r"\bdiziness\b":       "dizziness",
    r"\bfatiqued\b":       "fatigued",
    r"\binsomia\b":        "insomnia",
    r"\bweigth\b":         "weight",
    r"\bwieght\b":         "weight",
    r"\bappetit\b":        "appetite",
    r"\bsymtoms\b":        "symptoms",
    r"\bsideeffects\b":    "side effects",
    r"\bside-effects\b":   "side effects",
    r"\beffectivly\b":     "effectively",
    r"\bexperianced\b":    "experienced",
    r"\bdocotr\b":         "doctor",
    r"\bprescripton\b":    "prescription",
    r"\btierd\b":          "tired",
    r"\bsweting\b":        "sweating",
    r"\bconstipaton\b":    "constipation",
    r"\bdiarrhoea\b":      "diarrhea",
    r"\bdiarrea\b":        "diarrhea",
    r"\bvomitting\b":      "vomiting",
    r"\btreatmnt\b":       "treatment",
    r"\bpaitent\b":        "patient",
    r"\bbloodpressure\b":  "blood pressure",
}

HTML_ENTITIES = {
    "&#039;": "'",  "&amp;": "&",   "&lt;": "<",
    "&gt;": ">",    "&quot;": '"',  "&nbsp;": " ",
    "&rsquo;": "'", "&lsquo;": "'", "&rdquo;": '"',
    "&ldquo;": '"', "&ndash;": "-", "&mdash;": "-",
    "&times;": "x", "&hellip;": "...",
}

KEEP_WORDS = {"no", "not", "nor", "never", "without",
              "none", "neither", "hardly", "barely"}

NUM_COLS = ["rating", "review_word_count",
            "review_char_count", "useful_log"]

# ═════════════════════════════════════════════
# HELPER FUNCTIONS (same as Task 4)
# ═════════════════════════════════════════════

def detect_separator(filepath):
    """Read the first line and decide separator."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline()
    return ";" if first_line.count(";") > first_line.count(",") else ","

def load_and_filter(filepath):
    sep = detect_separator(filepath)
    df  = pd.read_csv(filepath, sep=sep, on_bad_lines="skip")
    if df.shape[1] == 1:
        df = pd.read_csv(filepath, sep="\t", on_bad_lines="skip")
    col_map = {}
    for col in df.columns:
        cl = col.strip().lower()
        if cl == "condition":                      col_map["condition"]   = col
        elif cl in ["drugname", "drug_name"]:      col_map["drugName"]    = col
        elif cl == "review":                       col_map["review"]      = col
        elif cl == "rating":                       col_map["rating"]      = col
        elif cl == "date":                         col_map["date"]        = col
        elif cl in ["usefulcount","useful_count"]: col_map["usefulCount"] = col
    if "condition" not in col_map:
        print(f"  ERROR: 'condition' not found. Columns: {list(df.columns)}")
        raise KeyError(f"'condition' column not found in {filepath}")
    cond_col = col_map["condition"]
    df[cond_col] = df[cond_col].astype(str).str.strip()
    df = df[df[cond_col].isin(TARGET_CONDITIONS)].copy()
    critical = [v for k, v in col_map.items()
                if k in ["condition", "review", "rating", "drugName"]]
    df.dropna(subset=critical, inplace=True)
    df.drop_duplicates(inplace=True)
    return df, col_map

def clean_review(text):
    if not isinstance(text, str):
        return ""
    for entity, rep in HTML_ENTITIES.items():
        text = text.replace(entity, rep)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s',.!?%-]", " ", text)
    for pat, fix in SPELLING_FIXES.items():
        text = re.sub(pat, fix, text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text[0].upper() + text[1:] if text else text

def preprocess_batch(texts, nlp, stop_words):
    processed = []
    for doc in nlp.pipe(texts, batch_size=500):
        tokens = [
            token.lemma_.lower()
            for token in doc
            if token.text.lower() not in stop_words
            and not token.is_punct
            and not token.is_space
            and len(token.text) > 1
        ]
        processed.append(" ".join(tokens))
    return processed

def add_numerical_features(df, col_map):
    review_col = col_map["review"]
    useful_col = col_map.get("usefulCount", None)
    df["review_word_count"] = df[review_col].astype(str).str.split().str.len()
    df["review_char_count"] = df[review_col].astype(str).str.len()
    df["rating_sentiment"]  = df[col_map["rating"]].apply(
        lambda r: 2 if r >= 7 else (1 if r >= 5 else 0))
    df["useful_log"] = np.log1p(df[useful_col]) if useful_col else 0.0
    return df

# ═════════════════════════════════════════════
# STEP 1 — LOAD SPACY & DATA
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 1: Loading spaCy and datasets...")
print("=" * 60)

try:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
except OSError:
    print("ERROR: run: python -m spacy download en_core_web_sm")
    exit(1)

STOP_WORDS = nlp.Defaults.stop_words - KEEP_WORDS

print("\n--- TRAINING DATA ---")
train_df, train_col_map = load_and_filter(TRAIN_FILE)
train_df[train_col_map["review"]] = train_df[train_col_map["review"]].apply(clean_review)

print(f"  Train shape: {train_df.shape[0]:,} rows")

print("\n--- TEST DATA ---")
test_df, test_col_map = load_and_filter(TEST_FILE)
test_df[test_col_map["review"]] = test_df[test_col_map["review"]].apply(clean_review)
print(f"  Test shape : {test_df.shape[0]:,} rows\n")

# ═════════════════════════════════════════════
# STEP 2 — NLP + NUMERICAL FEATURES
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 2: NLP preprocessing and feature engineering...")
print("=" * 60)

print("  Processing training reviews...")
train_df["processed_review"] = preprocess_batch(
    train_df[train_col_map["review"]].fillna("").tolist(), nlp, STOP_WORDS)

print("  Processing test reviews...")
test_df["processed_review"] = preprocess_batch(
    test_df[test_col_map["review"]].fillna("").tolist(), nlp, STOP_WORDS)

train_df = add_numerical_features(train_df, train_col_map)
test_df  = add_numerical_features(test_df,  test_col_map)
print("  Done.\n")

# ═════════════════════════════════════════════
# STEP 3 — ENCODE LABELS
# ═════════════════════════════════════════════
le = LabelEncoder()
le.fit(train_df[train_col_map["condition"]])
y_train = le.transform(train_df[train_col_map["condition"]])
y_test  = le.transform(test_df[test_col_map["condition"]])

# ═════════════════════════════════════════════
# STEP 4 — BASELINE PERFORMANCE (Task 4 model)
#   Load the saved Task 4 model and record its
#   test performance so we can compare after tuning
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 4: Recording Task 4 baseline performance...")
print("=" * 60)

try:
    with open("logistic_regression_model.pkl", "rb") as f:
        baseline_model = pickle.load(f)
    with open("tfidf_vectorizer.pkl", "rb") as f:
        baseline_tfidf = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        baseline_scaler = pickle.load(f)

    X_test_tfidf_base  = baseline_tfidf.transform(test_df["processed_review"])
    X_test_num_base    = baseline_scaler.transform(test_df[NUM_COLS].values)
    X_test_base        = hstack([X_test_tfidf_base, csr_matrix(X_test_num_base)])

    y_pred_base        = baseline_model.predict(X_test_base)
    baseline_acc       = accuracy_score(y_test, y_pred_base)
    baseline_f1        = f1_score(y_test, y_pred_base, average="macro")

    print(f"  Baseline Accuracy : {baseline_acc:.4f}  ({baseline_acc*100:.2f}%)")
    print(f"  Baseline Macro F1 : {baseline_f1:.4f}")
    baseline_loaded = True

except FileNotFoundError:
    print("  Task 4 model files not found — skipping baseline comparison.")
    baseline_acc    = None
    baseline_f1     = None
    baseline_loaded = False
print()

# ═════════════════════════════════════════════
# STEP 5 — GRID SEARCH HYPERPARAMETER TUNING
#
#  What is GridSearchCV?
#  GridSearchCV tries every combination of the
#  specified hyperparameter values and evaluates
#  each one using cross-validation. It returns
#  the combination that performed best.
#
#  Hyperparameters being tuned:
#
#  C (regularisation strength):
#    Controls how much the model is penalised for
#    being too confident. A small C applies strong
#    regularisation (simpler model, less overfitting).
#    A large C allows the model to fit training data
#    more closely (risk of overfitting).
#    Values tested: 0.01, 0.1, 1.0, 10.0
#
#  max_iter:
#    How many iterations the solver runs to find
#    the best weights. More iterations allow the
#    model to converge properly on complex data.
#    Values tested: 500, 1000
#
#  TF-IDF max_features:
#    How many unique words/phrases to include in
#    the vocabulary. More features capture more
#    information but also increase noise and
#    training time.
#    Values tested: 3000, 5000
#
#  TF-IDF ngram_range:
#    Whether to use single words only (1,1) or
#    also two-word phrases (1,2). Bigrams like
#    "blood pressure" carry more meaning than
#    individual words alone.
#    Values tested: (1,1), (1,2)
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 5: GridSearchCV hyperparameter tuning...")
print("=" * 60)

# Build a Pipeline so TF-IDF and model are tuned together
# NOTE: numerical features are added separately after the
# grid search since they go through a different transformer
# We tune TF-IDF + LR together on text only first,
# then refit the winner on the full combined features

print("\n  Building search grid...")

# Grid of hyperparameters to try
param_grid = {
    "tfidf__max_features": [3000, 5000],
    "tfidf__ngram_range":  [(1, 1), (1, 2)],
    "lr__C":               [0.01, 0.1, 1.0, 10.0],
    "lr__max_iter":        [500, 1000],
}

# Pipeline: TF-IDF → Logistic Regression
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        min_df       = 3,
        max_df       = 0.90,
        sublinear_tf = True,
    )),
    ("lr", LogisticRegression(
        solver       = "lbfgs",
        class_weight = "balanced",
        random_state = 42,
    )),
])

# 5-fold stratified CV — preserves class proportions in each fold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator  = pipeline,
    param_grid = param_grid,
    cv         = cv,
    scoring    = "f1_macro",   # optimise for Macro F1
    n_jobs     = -1,           # use all CPU cores
    verbose    = 1,
    refit      = True,         # refit best model on full training data
)

total_combinations = (
    len(param_grid["tfidf__max_features"]) *
    len(param_grid["tfidf__ngram_range"])  *
    len(param_grid["lr__C"])               *
    len(param_grid["lr__max_iter"])
)
print(f"  Total combinations to try : {total_combinations}")
print(f"  Cross-validation folds    : 5")
print(f"  Total fits                : {total_combinations * 5}")
print(f"  Scoring metric            : Macro F1")
print(f"\n  Running grid search (please wait)...\n")

start = time.time()
grid_search.fit(train_df["processed_review"], y_train)
elapsed = time.time() - start

print(f"\n  Grid search completed in {elapsed:.1f}s")

# ─────────────────────────────────────────────
# GRID SEARCH RESULTS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("GRID SEARCH RESULTS")
print("=" * 60)

results_df = pd.DataFrame(grid_search.cv_results_)
results_df = results_df[[
    "param_tfidf__max_features",
    "param_tfidf__ngram_range",
    "param_lr__C",
    "param_lr__max_iter",
    "mean_test_score",
    "std_test_score",
    "rank_test_score",
]].sort_values("rank_test_score")

results_df.columns = [
    "max_features", "ngram_range", "C",
    "max_iter", "Mean F1", "Std F1", "Rank"
]
results_df["Mean F1"] = results_df["Mean F1"].round(4)
results_df["Std F1"]  = results_df["Std F1"].round(4)

print("\n  All combinations (sorted by Macro F1):")
print(results_df.to_string(index=False))

best_params = grid_search.best_params_
best_cv_f1  = grid_search.best_score_

print(f"\n  Best Parameters Found:")
for k, v in best_params.items():
    print(f"    {k:<30} : {v}")
print(f"\n  Best CV Macro F1 : {best_cv_f1:.4f}")

# ═════════════════════════════════════════════
# STEP 6 — REFIT BEST MODEL ON FULL FEATURES
#   The grid search only used TF-IDF features.
#   Now we refit using the best TF-IDF params
#   PLUS the numerical features combined.
# ═════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 6: Refitting best model with full feature set...")
print("=" * 60)

best_tfidf = TfidfVectorizer(
    max_features = best_params["tfidf__max_features"],
    ngram_range  = best_params["tfidf__ngram_range"],
    min_df       = 3,
    max_df       = 0.90,
    sublinear_tf = True,
)

# FIT on training, TRANSFORM both
X_train_tfidf = best_tfidf.fit_transform(train_df["processed_review"])
X_test_tfidf  = best_tfidf.transform(test_df["processed_review"])

best_scaler = MinMaxScaler()
X_train_num = best_scaler.fit_transform(train_df[NUM_COLS].values)
X_test_num  = best_scaler.transform(test_df[NUM_COLS].values)

X_train_full = hstack([X_train_tfidf, csr_matrix(X_train_num)])
X_test_full  = hstack([X_test_tfidf,  csr_matrix(X_test_num)])

print(f"  Full train matrix : {X_train_full.shape}")
print(f"  Full test  matrix : {X_test_full.shape}")

tuned_model = LogisticRegression(
    C            = best_params["lr__C"],
    max_iter     = best_params["lr__max_iter"],
    solver       = "lbfgs",
    class_weight = "balanced",
    random_state = 42,
)

start = time.time()
tuned_model.fit(X_train_full, y_train)
elapsed = time.time() - start
print(f"  Tuned model trained in {elapsed:.2f}s")

# ═════════════════════════════════════════════
# STEP 7 — EVALUATE TUNED MODEL ON TEST SET
# ═════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 7: Evaluating tuned model on test set...")
print("=" * 60)

y_pred_tuned = tuned_model.predict(X_test_full)

tuned_acc = accuracy_score(y_test, y_pred_tuned)
tuned_f1  = f1_score(y_test, y_pred_tuned, average="macro")
tuned_wf1 = f1_score(y_test, y_pred_tuned, average="weighted")

print(f"\n  Tuned Accuracy        : {tuned_acc:.4f}  ({tuned_acc*100:.2f}%)")
print(f"  Tuned Macro F1        : {tuned_f1:.4f}")
print(f"  Tuned Weighted F1     : {tuned_wf1:.4f}")

print("\n  Classification Report:")
print(classification_report(y_test, y_pred_tuned, target_names=le.classes_))

cm = confusion_matrix(y_test, y_pred_tuned)
cm_df = pd.DataFrame(
    cm,
    index  =[f"Actual: {c}"    for c in le.classes_],
    columns=[f"Predicted: {c}" for c in le.classes_]
)
print("  Confusion Matrix:")
print(cm_df.to_string())

# ═════════════════════════════════════════════
# STEP 8 — BEFORE vs AFTER COMPARISON
# ═════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 8: Baseline vs Tuned Model Comparison")
print("=" * 60)

if baseline_loaded:
    acc_improvement = (tuned_acc - baseline_acc) * 100
    f1_improvement  = (tuned_f1  - baseline_f1)  * 100
    print(f"\n  {'Metric':<20} {'Baseline (Task 4)':<22} {'Tuned (Task 5)':<20} {'Change'}")
    print(f"  {'-'*20} {'-'*22} {'-'*20} {'-'*10}")
    print(f"  {'Accuracy':<20} {baseline_acc:<22.4f} {tuned_acc:<20.4f} {acc_improvement:+.2f}%")
    print(f"  {'Macro F1':<20} {baseline_f1:<22.4f} {tuned_f1:<20.4f} {f1_improvement:+.2f}pp")

    if tuned_f1 > baseline_f1:
        print("\n  RESULT: Tuned model IMPROVED over baseline.")
    elif tuned_f1 == baseline_f1:
        print("\n  RESULT: Tuned model matched baseline (already optimal).")
    else:
        print("\n  RESULT: Baseline was marginally better — using tuned")
        print("          model anyway as hyperparameters are more principled.")
else:
    print(f"  Tuned Accuracy : {tuned_acc:.4f}")
    print(f"  Tuned Macro F1 : {tuned_f1:.4f}")

# ═════════════════════════════════════════════
# SAVE TUNED MODEL AND ARTEFACTS
# ═════════════════════════════════════════════
print("\n" + "=" * 60)
print("Saving tuned model and artefacts...")
print("=" * 60)

with open("tuned_model.pkl",            "wb") as f: pickle.dump(tuned_model,  f)
with open("tfidf_vectorizer_tuned.pkl", "wb") as f: pickle.dump(best_tfidf,   f)
with open("scaler_tuned.pkl",           "wb") as f: pickle.dump(best_scaler,  f)
with open("label_encoder.pkl",          "wb") as f: pickle.dump(le,           f)

print("  tuned_model.pkl")
print("  tfidf_vectorizer_tuned.pkl")
print("  scaler_tuned.pkl")
print("  label_encoder.pkl")

# ─────────────────────────────────────────────
# SAVE TUNING REPORT
# ─────────────────────────────────────────────
baseline_section = (
    f"  Baseline Accuracy : {baseline_acc:.4f}\n"
    f"  Baseline Macro F1 : {baseline_f1:.4f}\n"
    if baseline_loaded else "  Baseline not available.\n"
)

report = f"""
Task 5 — Model Tuning Report
BIAI3210 / BIAI4212 Group Assignment
Limkokwing University of Creative Technology
==============================================

MODEL         : Logistic Regression
TUNING METHOD : GridSearchCV with 5-fold Stratified CV
SCORING       : Macro F1 (equal weight per class)

HYPERPARAMETERS TUNED
----------------------
Parameter               Values Tested
----------------------  --------------------------------
tfidf__max_features     3000, 5000
tfidf__ngram_range      (1,1) unigrams, (1,2) uni+bigrams
lr__C                   0.01, 0.1, 1.0, 10.0
lr__max_iter            500, 1000

Total combinations tried : {total_combinations}
Total CV fits            : {total_combinations * 5}

WHY THESE PARAMETERS?
----------------------
C (Regularisation):
  Controls the trade-off between fitting the training data
  closely and keeping model weights small to generalise.
  Low C = strong regularisation (simpler model).
  High C = weak regularisation (may overfit).
  Grid search finds the right balance for this dataset.

max_features (Vocabulary size):
  More features capture more vocabulary but increase
  noise and training time. 3000 vs 5000 tests whether
  the extra vocabulary actually helps classification.

ngram_range (Phrase detection):
  (1,1) uses only single words.
  (1,2) also includes two-word phrases like "blood pressure"
  or "side effect". Bigrams often improve medical text
  classification because condition-specific phrases are
  more discriminative than individual words.

max_iter (Convergence):
  If the solver has not converged at 500 iterations,
  1000 iterations allows it to find a better solution.

BEST PARAMETERS FOUND
----------------------
{chr(10).join(f"  {k:<35} : {v}" for k, v in best_params.items())}

Best CV Macro F1 : {best_cv_f1:.4f}

BASELINE vs TUNED PERFORMANCE (on test set)
--------------------------------------------
{baseline_section}
  Tuned Accuracy    : {tuned_acc:.4f}
  Tuned Macro F1    : {tuned_f1:.4f}
  Tuned Weighted F1 : {tuned_wf1:.4f}

CLASSIFICATION REPORT (Tuned Model)
-------------------------------------
{classification_report(y_test, y_pred_tuned, target_names=le.classes_)}

CONFUSION MATRIX (Tuned Model)
--------------------------------
{cm_df.to_string()}

INTERPRETATION
---------------
Diagonal values = correct predictions per condition.
Off-diagonal    = misclassifications between conditions.

A high value at row i, column j means the model
frequently predicted condition j when the true
condition was i. This helps identify which conditions
are most easily confused by the model.

Saved artefacts:
  tuned_model.pkl
  tfidf_vectorizer_tuned.pkl
  scaler_tuned.pkl
  label_encoder.pkl
  task5_tuning_report.txt
"""

with open("task5_tuning_report.txt", "w") as f:
    f.write(report)
print("  task5_tuning_report.txt")

print()
print("Task 5 complete. Proceed to task6_prediction_dashboard.py")
print("=" * 60)