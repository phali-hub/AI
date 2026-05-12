"""
Task 4 - Model Training


Script: task4_model_training.py

Model  : Logistic Regression (selected in Task 3)
Reason : Highest Macro F1 in cross-validation;
         optimised for high-dimensional TF-IDF sparse features.

IMPORTANT — Train/Test data handling:
  - The TF-IDF vectorizer and MinMaxScaler are FIT on
    training data only, then TRANSFORM applied to both
    train and test data.
  - This prevents data leakage (test data must never
    influence the learning of any transformation).

Input files:
  drugsComTrain_raw.csv   — training data
  drugsComTest_raw.csv    — test data

Output files:
  logistic_regression_model.pkl   — trained model
  tfidf_vectorizer.pkl            — fitted vectorizer (Task 6)
  label_encoder.pkl               — fitted encoder (Task 6)
  scaler.pkl                      — fitted scaler (Task 6)
  task4_training_report.txt       — performance report
"""

import pandas as pd
import numpy as np
import re
import pickle
import time

import spacy
from sklearn.linear_model    import LogisticRegression
from sklearn.preprocessing   import LabelEncoder, MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics         import (classification_report,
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
    r"\bdizzyness\b":      "dizziness",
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
    r"\bexperiance\b":     "experience",
    r"\bdocotr\b":         "doctor",
    r"\bprscription\b":    "prescription",
    r"\bprescripton\b":    "prescription",
    r"\btierd\b":          "tired",
    r"\bsweting\b":        "sweating",
    r"\bconstipaton\b":    "constipation",
    r"\bdiarrhoea\b":      "diarrhea",
    r"\bdiarrea\b":        "diarrhea",
    r"\bvomitig\b":        "vomiting",
    r"\bvomitting\b":      "vomiting",
    r"\btreatmnt\b":       "treatment",
    r"\btreatement\b":     "treatment",
    r"\bpaitent\b":        "patient",
    r"\bdosege\b":         "dosage",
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

# ═════════════════════════════════════════════
# HELPER FUNCTIONS
# ═════════════════════════════════════════════

def detect_separator(filepath):
    """Read the first line of the file and decide whether it is
    semicolon-separated or comma-separated."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline()
    return ";" if first_line.count(";") > first_line.count(",") else ","


def load_and_filter(filepath):
    """Load a raw CSV, auto-detect separator, detect columns,
    filter to 3 conditions."""
    print(f"  Loading: {filepath}")
    sep = detect_separator(filepath)
    print(f"  Detected separator: '{sep}'")
    df = pd.read_csv(filepath, sep=sep, on_bad_lines="skip")
    print(f"  Raw shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # If still only 1 column the file might use tab separation
    if df.shape[1] == 1:
        df = pd.read_csv(filepath, sep="\t", on_bad_lines="skip")
        print(f"  Retried with tab separator: {df.shape[1]} columns")

    # Auto-detect columns
    col_map = {}
    for col in df.columns:
        cl = col.strip().lower()
        if cl == "condition":                      col_map["condition"]   = col
        elif cl in ["drugname", "drug_name"]:      col_map["drugName"]    = col
        elif cl == "review":                       col_map["review"]      = col
        elif cl == "rating":                       col_map["rating"]      = col
        elif cl == "date":                         col_map["date"]        = col
        elif cl in ["usefulcount", "useful_count"]:col_map["usefulCount"] = col

    # If condition still not found print columns and exit clearly
    if "condition" not in col_map:
        print(f"  ERROR: Could not find 'condition' column.")
        print(f"  Columns found: {list(df.columns)}")
        raise KeyError(
            f"'condition' column not found in {filepath}. "
            f"Columns are: {list(df.columns)}"
        )

    cond_col   = col_map["condition"]
    review_col = col_map["review"]

    # Normalise condition column
    df[cond_col] = df[cond_col].astype(str).str.strip()

    # Filter to target conditions
    df = df[df[cond_col].isin(TARGET_CONDITIONS)].copy()
    print(f"  After filter: {df.shape[0]:,} rows")
    print(f"  Distribution:\n{df[cond_col].value_counts().to_string()}")

    # Drop rows missing critical fields
    critical = [v for k, v in col_map.items()
                if k in ["condition", "review", "rating", "drugName"]]
    df.dropna(subset=critical, inplace=True)
    df.drop_duplicates(inplace=True)
    print(f"  After cleaning: {df.shape[0]:,} rows\n")
    return df, col_map


def clean_review(text):
    """HTML decode → strip tags → remove special chars →
       fix spelling → collapse spaces → capitalise."""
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


def preprocess_text_batch(texts, nlp, stop_words):
    """Tokenise, remove stopwords, lemmatise using spaCy pipe."""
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
    """Derive numerical features from existing columns."""
    review_col = col_map["review"]
    useful_col = col_map.get("usefulCount", None)

    df["review_word_count"] = df[review_col].astype(str).str.split().str.len()
    df["review_char_count"] = df[review_col].astype(str).str.len()
    df["rating_sentiment"]  = df[col_map["rating"]].apply(
        lambda r: 2 if r >= 7 else (1 if r >= 5 else 0)
    )
    if useful_col:
        df["useful_log"] = np.log1p(df[useful_col])
    else:
        df["useful_log"] = 0.0
    return df


# ═════════════════════════════════════════════
# STEP 1 — LOAD SPACY
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 1: Loading spaCy model...")
print("=" * 60)
try:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
except OSError:
    print("ERROR: run: python -m spacy download en_core_web_sm")
    exit(1)

STOP_WORDS = nlp.Defaults.stop_words - KEEP_WORDS
print(f"  spaCy loaded. Stopwords: {len(STOP_WORDS)}")
print()

# ═════════════════════════════════════════════
# STEP 2 — LOAD & CLEAN BOTH DATASETS
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 2: Loading and cleaning datasets...")
print("=" * 60)

print("\n--- TRAINING DATA ---")
train_df, train_col_map = load_and_filter(TRAIN_FILE)
review_col_train = train_col_map["review"]
train_df[review_col_train] = train_df[review_col_train].apply(clean_review)

print("--- TEST DATA ---")
test_df, test_col_map = load_and_filter(TEST_FILE)
review_col_test = test_col_map["review"]
test_df[review_col_test] = test_df[review_col_test].apply(clean_review)

# ═════════════════════════════════════════════
# STEP 3 — TEXT PREPROCESSING (NLP PIPELINE)
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 3: NLP preprocessing (tokenise → stopwords → lemmatise)...")
print("=" * 60)

print(f"  Processing {len(train_df):,} training reviews...")
train_texts = train_df[review_col_train].fillna("").tolist()
train_processed = preprocess_text_batch(train_texts, nlp, STOP_WORDS)
train_df["processed_review"] = train_processed
print(f"  Training done.")

print(f"  Processing {len(test_df):,} test reviews...")
test_texts = test_df[review_col_test].fillna("").tolist()
test_processed = preprocess_text_batch(test_texts, nlp, STOP_WORDS)
test_df["processed_review"] = test_processed
print(f"  Test done.\n")

# ═════════════════════════════════════════════
# STEP 4 — NUMERICAL FEATURE ENGINEERING
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 4: Numerical feature engineering...")
print("=" * 60)

train_df = add_numerical_features(train_df, train_col_map)
test_df  = add_numerical_features(test_df,  test_col_map)
print("  Features added: review_word_count, review_char_count,")
print("                  rating_sentiment, useful_log\n")

# ═════════════════════════════════════════════
# STEP 5 — ENCODE TARGET LABELS
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 5: Encoding target labels...")
print("=" * 60)

cond_col_train = train_col_map["condition"]
cond_col_test  = test_col_map["condition"]

le = LabelEncoder()
# FIT on training labels only
le.fit(train_df[cond_col_train])

y_train = le.transform(train_df[cond_col_train])
y_test  = le.transform(test_df[cond_col_test])

print("  Label encoding (fit on training data only):")
for i, cls in enumerate(le.classes_):
    tr = (y_train == i).sum()
    te = (y_test  == i).sum()
    print(f"    {i} = {cls:<25} train={tr:,}  test={te:,}")

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)
print("  Saved: label_encoder.pkl\n")

# ═════════════════════════════════════════════
# STEP 6 — TF-IDF VECTORISATION
#   FIT on training text only → TRANSFORM both
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 6: TF-IDF Vectorisation (fit on train, transform both)...")
print("=" * 60)

tfidf = TfidfVectorizer(
    max_features = 5000,
    ngram_range  = (1, 2),
    min_df       = 3,
    max_df       = 0.90,
    sublinear_tf = True,
)

# FIT on training data only
X_train_tfidf = tfidf.fit_transform(train_df["processed_review"])
# TRANSFORM test data using the fitted vectorizer
X_test_tfidf  = tfidf.transform(test_df["processed_review"])

print(f"  Vocabulary size      : {len(tfidf.vocabulary_):,}")
print(f"  Train TF-IDF shape   : {X_train_tfidf.shape}")
print(f"  Test  TF-IDF shape   : {X_test_tfidf.shape}")

with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)
print("  Saved: tfidf_vectorizer.pkl\n")

# ═════════════════════════════════════════════
# STEP 7 — NUMERICAL SCALING
#   FIT on training data only → TRANSFORM both
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 7: Min-Max Scaling (fit on train, transform both)...")
print("=" * 60)

NUM_COLS = ["rating", "review_word_count",
            "review_char_count", "useful_log"]

scaler = MinMaxScaler()

# FIT on training data only
X_train_num = scaler.fit_transform(train_df[NUM_COLS].values)
# TRANSFORM test data using the fitted scaler
X_test_num  = scaler.transform(test_df[NUM_COLS].values)

print(f"  Numerical features scaled: {NUM_COLS}")

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("  Saved: scaler.pkl\n")

# ═════════════════════════════════════════════
# STEP 8 — COMBINE FEATURES INTO FINAL MATRICES
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 8: Combining TF-IDF + numerical features...")
print("=" * 60)

from scipy.sparse import hstack, csr_matrix

X_train = hstack([X_train_tfidf, csr_matrix(X_train_num)])
X_test  = hstack([X_test_tfidf,  csr_matrix(X_test_num)])

print(f"  Final train matrix : {X_train.shape}")
print(f"  Final test  matrix : {X_test.shape}\n")

# ═════════════════════════════════════════════
# STEP 9 — TRAIN LOGISTIC REGRESSION
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 9: Training Logistic Regression model...")
print("=" * 60)

model = LogisticRegression(
    max_iter     = 1000,
    solver       = "lbfgs",
    class_weight = "balanced",
    C            = 1.0,           # regularisation strength (tuned in Task 5)
    random_state = 42,
)

start = time.time()
model.fit(X_train, y_train)
elapsed = time.time() - start

print(f"  Training complete in {elapsed:.2f}s")

with open("logistic_regression_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("  Saved: logistic_regression_model.pkl\n")

# ═════════════════════════════════════════════
# STEP 10 — EVALUATE ON TEST SET
# ═════════════════════════════════════════════
print("=" * 60)
print("STEP 10: Evaluating on test set...")
print("=" * 60)

y_pred = model.predict(X_test)

acc    = accuracy_score(y_test, y_pred)
mac_f1 = f1_score(y_test, y_pred, average="macro")
wgt_f1 = f1_score(y_test, y_pred, average="weighted")

print(f"\n  Test Accuracy       : {acc:.4f}  ({acc*100:.2f}%)")
print(f"  Macro F1-score      : {mac_f1:.4f}")
print(f"  Weighted F1-score   : {wgt_f1:.4f}")

print("\n  Classification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=le.classes_
))

print("  Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index  =[f"Actual: {c}"    for c in le.classes_],
    columns=[f"Predicted: {c}" for c in le.classes_]
)
print(cm_df.to_string())

# ═════════════════════════════════════════════
# SAVE TRAINING REPORT
# ═════════════════════════════════════════════
report_text = f"""
Task 4 — Model Training Report
BIAI3210 / BIAI4212 Group Assignment
Limkokwing University of Creative Technology
==============================================

MODEL         : Logistic Regression
SOLVER        : lbfgs (multinomial)
REGULARISATION: C = 1.0 (tuned in Task 5)
CLASS WEIGHT  : balanced
TRAIN SIZE    : {X_train.shape[0]:,} samples
TEST SIZE     : {X_test.shape[0]:,} samples
FEATURE DIM   : {X_train.shape[1]} features
TRAIN TIME    : {elapsed:.2f}s

DATA LEAKAGE PREVENTION
------------------------
The TF-IDF vectorizer, MinMaxScaler, and LabelEncoder
were ALL fitted exclusively on the training dataset.
The test dataset was only transformed using the already-
fitted objects. This ensures the model has no prior
knowledge of the test distribution.

PERFORMANCE ON TEST SET
------------------------
Accuracy         : {acc:.4f}  ({acc*100:.2f}%)
Macro F1-score   : {mac_f1:.4f}
Weighted F1-score: {wgt_f1:.4f}

Classification Report:
{classification_report(y_test, y_pred, target_names=le.classes_)}

Confusion Matrix:
{cm_df.to_string()}

INTERPRETATION
---------------
- Precision: Of all reviews predicted as condition X,
  what fraction truly had condition X?
- Recall   : Of all reviews that truly had condition X,
  what fraction did the model correctly identify?
- F1-score : Harmonic mean of precision and recall.
  A high F1 means the model is both precise and complete.
- The confusion matrix shows which conditions the model
  confuses most. Off-diagonal values indicate errors.

Saved files:
  logistic_regression_model.pkl
  tfidf_vectorizer.pkl
  label_encoder.pkl
  scaler.pkl
  task4_training_report.txt
"""

with open("task4_training_report.txt", "w") as f:
    f.write(report_text)
print("\n  Saved: task4_training_report.txt")

print()
print("Task 4 complete. Proceed to task5_model_tuning.py")
print("=" * 60)