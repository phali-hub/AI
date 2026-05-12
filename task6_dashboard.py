"""
Task 6 - Prediction Dashboard Backend
Script: task6_prediction_dashboard.py

Purpose:
  Loads the tuned Logistic Regression model from Task 5
  and runs a Flask web server that serves the prediction
  dashboard HTML page and handles prediction API requests.

  The dashboard allows a user to:
    1. Enter patient symptoms / review text
    2. Enter a drug name and rating
    3. Get a predicted condition (Depression, High Blood
       Pressure, or Diabetes Type 2)
    4. See confidence scores for all three conditions
    5. View recommended drugs based on the predicted
       condition and reviews from similar patients

Usage:
  python task6_prediction_dashboard.py
  Then open: http://localhost:5000

Dependencies:
  pip install flask spacy scikit-learn pandas numpy
  python -m spacy download en_core_web_sm
"""

import os
import re
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory

import spacy
from scipy.sparse import hstack, csr_matrix

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
MODEL_FILE     = "tuned_model.pkl"
TFIDF_FILE     = "tfidf_vectorizer_tuned.pkl"
SCALER_FILE    = "scaler_tuned.pkl"
ENCODER_FILE   = "label_encoder.pkl"
TRAIN_DATA     = "drugsComTrain_raw.csv"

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
    r"\bdiziness\b":       "dizziness",
    r"\bfatiqued\b":       "fatigued",
    r"\binsomia\b":        "insomnia",
    r"\bweigth\b":         "weight",
    r"\bappetit\b":        "appetite",
    r"\bsymtoms\b":        "symptoms",
    r"\bside-effects\b":   "side effects",
    r"\beffectivly\b":     "effectively",
    r"\bexperianced\b":    "experienced",
    r"\bdocotr\b":         "doctor",
    r"\btierd\b":          "tired",
    r"\bdiarrhoea\b":      "diarrhea",
    r"\bvomitting\b":      "vomiting",
    r"\btreatmnt\b":       "treatment",
    r"\bpaitent\b":        "patient",
}

HTML_ENTITIES = {
    "&#039;": "'", "&amp;": "&", "&lt;": "<",
    "&gt;": ">",   "&quot;": '"', "&nbsp;": " ",
}

KEEP_WORDS = {"no", "not", "nor", "never", "without",
              "none", "neither", "hardly", "barely"}

TARGET_CONDITIONS = ["Depression", "High Blood Pressure", "Diabetes, Type 2"]

# ─────────────────────────────────────────────
# LOAD ARTEFACTS
# ─────────────────────────────────────────────
print("Loading model artefacts...")

with open(MODEL_FILE,   "rb") as f: model   = pickle.load(f)
with open(TFIDF_FILE,   "rb") as f: tfidf   = pickle.load(f)
with open(SCALER_FILE,  "rb") as f: scaler  = pickle.load(f)
with open(ENCODER_FILE, "rb") as f: le      = pickle.load(f)

print(f"  Model loaded   : {type(model).__name__}")
print(f"  Classes        : {list(le.classes_)}")

# Load spaCy
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
STOP_WORDS = nlp.Defaults.stop_words - KEEP_WORDS
print("  spaCy loaded.")

# Load training data for drug recommendations
print("  Loading training data for recommendations...")
try:
    # Auto-detect separator
    with open(TRAIN_DATA, "r", encoding="utf-8", errors="ignore") as _f:
        _first = _f.readline()
    _sep = ";" if _first.count(";") > _first.count(",") else ","
    train_df = pd.read_csv(TRAIN_DATA, sep=_sep, on_bad_lines="skip")
    if train_df.shape[1] == 1:
        train_df = pd.read_csv(TRAIN_DATA, sep="\t", on_bad_lines="skip")

    col_map  = {}
    for col in train_df.columns:
        cl = col.strip().lower()
        if cl == "condition":                      col_map["condition"]   = col
        elif cl in ["drugname", "drug_name"]:      col_map["drugName"]    = col
        elif cl == "review":                       col_map["review"]      = col
        elif cl == "rating":                       col_map["rating"]      = col
        elif cl in ["usefulcount","useful_count"]: col_map["usefulCount"] = col

    train_df[col_map["condition"]] = train_df[col_map["condition"]].astype(str).str.strip()
    train_df = train_df[train_df[col_map["condition"]].isin(TARGET_CONDITIONS)].copy()
    train_df.dropna(subset=[col_map["condition"], col_map["drugName"], col_map["rating"]], inplace=True)
    print(f"  Training data  : {len(train_df):,} rows loaded.")
except Exception as e:
    print(f"  Warning: Could not load training data ({e}). Recommendations disabled.")
    train_df = None
    col_map  = {}

print("All artefacts ready.\n")

# ─────────────────────────────────────────────
# PREPROCESSING HELPERS
# ─────────────────────────────────────────────
def clean_text(text):
    if not isinstance(text, str):
        return ""
    for entity, rep in HTML_ENTITIES.items():
        text = text.replace(entity, rep)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s',.!?%-]", " ", text)
    for pat, fix in SPELLING_FIXES.items():
        text = re.sub(pat, fix, text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()

def preprocess_text(text):
    text = clean_text(text).lower()
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    doc    = nlp(text)
    tokens = [
        token.lemma_.lower()
        for token in doc
        if token.text.lower() not in STOP_WORDS
        and not token.is_punct
        and not token.is_space
        and len(token.text) > 1
    ]
    return " ".join(tokens)

def get_recommendations(condition, top_n=5):
    """Return top N drugs for the predicted condition based on avg rating."""
    if train_df is None or not col_map:
        return []
    cond_df = train_df[train_df[col_map["condition"]] == condition].copy()
    if cond_df.empty:
        return []
    drug_stats = (
        cond_df.groupby(col_map["drugName"])
        .agg(
            avg_rating  = (col_map["rating"],    "mean"),
            review_count= (col_map["rating"],    "count"),
            sample_review=(col_map["review"],    "first"),
        )
        .reset_index()
        .rename(columns={col_map["drugName"]: "drug"})
    )
    drug_stats = drug_stats[drug_stats["review_count"] >= 3]
    drug_stats = drug_stats.sort_values(
        ["avg_rating", "review_count"], ascending=False
    ).head(top_n)

    results = []
    for _, row in drug_stats.iterrows():
        review = str(row["sample_review"])[:200] + "..." if len(str(row["sample_review"])) > 200 else str(row["sample_review"])
        results.append({
            "drug":         row["drug"],
            "avg_rating":   round(float(row["avg_rating"]), 1),
            "review_count": int(row["review_count"]),
            "sample_review":review,
        })
    return results

# ─────────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────────
app = Flask(__name__, static_folder=".")

@app.route("/")
def index():
    return send_from_directory(".", "dashboard.html")

@app.route("/predict", methods=["POST"])
def predict():
    data    = request.get_json()
    review  = data.get("review", "")
    rating  = float(data.get("rating", 5))
    useful  = float(data.get("usefulCount", 0))
    manual_cond = data.get("manual_condition", "") 

    # CASE 1: Manual Selection (Bypass AI)
    if manual_cond:
        recommendations = get_recommendations(manual_cond)
        return jsonify({
            "condition": manual_cond,
            "confidence": 100.0,
            "confidences": {manual_cond: 100.0},
            "recommendations": recommendations,
            "manual": True
        })

    # CASE 2: AI Prediction (Standard path)
    if not review.strip():
        return jsonify({"error": "Please enter a review or symptoms."}), 400

    # Preprocess text
    processed = preprocess_text(review)

    # TF-IDF Transform
    tfidf_vec = tfidf.transform([processed])

    # Numerical features (matched to Task 5 scaler)
    word_count = len(review.split())
    char_count = len(review)
    useful_log = np.log1p(useful)
    
    # Note: Ensure the order [rating, word_count, char_count, useful_log] 
    # matches EXACTLY what you used in Task 5 scaler fitting.
    num_vec = scaler.transform([[rating, word_count, char_count, useful_log]])
    X = hstack([tfidf_vec, csr_matrix(num_vec)])

    # Run Model
    pred_idx   = model.predict(X)[0]
    pred_proba = model.predict_proba(X)[0]
    condition  = le.classes_[pred_idx]

    # Build confidence dict for the bars
    confidences = {
        le.classes_[i]: round(float(pred_proba[i]) * 100, 1)
        for i in range(len(le.classes_))
    }

    # Fetch Drugs from training data based on AI result
    recommendations = get_recommendations(condition)

    return jsonify({
        "condition":       condition,
        "confidence":      round(float(pred_proba[pred_idx]) * 100, 1),
        "confidences":     confidences,
        "recommendations": recommendations,
        "manual": False
    })

if __name__ == "__main__":
    print("Starting prediction dashboard...")
    print("Open your browser at: http://localhost:5000")
    print("Press Ctrl+C to stop.\n")
    app.run(debug=False, port=5000)