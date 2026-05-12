
import pandas as pd
import re

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
INPUT_FILE  = "drugsComTrain_raw.csv"
OUTPUT_FILE = "drug_reviews_filtered.csv"

TARGET_CONDITIONS = [
    "Depression",
    "High Blood Pressure",
    "Diabetes, Type 2"
]

# ─────────────────────────────────────────────
# COMMON MISSPELLING DICTIONARY
# ─────────────────────────────────────────────
SPELLING_FIXES = {
    r"\bdepresion\b":      "depression",
    r"\bdepresed\b":       "depressed",
    r"\bdepresing\b":      "depressing",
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
    r"\bsweeting\b":       "sweating",
    r"\bsweting\b":        "sweating",
    r"\bconstipaton\b":    "constipation",
    r"\bconstipaion\b":    "constipation",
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

# ─────────────────────────────────────────────
# HTML ENTITY MAP
# ─────────────────────────────────────────────
HTML_ENTITIES = {
    "&#039;":  "'",
    "&amp;":   "&",
    "&lt;":    "<",
    "&gt;":    ">",
    "&quot;":  '"',
    "&nbsp;":  " ",
    "&rsquo;": "'",
    "&lsquo;": "'",
    "&rdquo;": '"',
    "&ldquo;": '"',
    "&ndash;": "-",
    "&mdash;": "-",
    "&times;": "x",
    "&hellip;":"...",
}

# ─────────────────────────────────────────────
# TEXT CLEANING FUNCTION
# ─────────────────────────────────────────────
def clean_review(text):
    """
    Cleans a single review string through 6 steps:
      1. Decode HTML entities
      2. Remove residual HTML tags
      3. Remove special characters (keep letters, digits, basic punctuation)
      4. Fix common misspellings
      5. Collapse multiple whitespace into single space
      6. Capitalise the first letter of the review
    """
    if not isinstance(text, str):
        return text

    # Step 1 — Decode HTML entities
    for entity, replacement in HTML_ENTITIES.items():
        text = text.replace(entity, replacement)

    # Step 2 — Strip any remaining HTML tags e.g. <br />, <span>
    text = re.sub(r"<[^>]+>", " ", text)

    # Step 3 — Remove special characters
    #   Keep: letters, digits, spaces, apostrophes, commas,
    #         periods, exclamation marks, question marks, hyphens, %
    text = re.sub(r"[^a-zA-Z0-9\s',.!?%-]", " ", text)

    # Step 4 — Fix common misspellings (case-insensitive)
    for pattern, correction in SPELLING_FIXES.items():
        text = re.sub(pattern, correction, text, flags=re.IGNORECASE)

    # Step 5 — Collapse multiple spaces / newlines into one space
    text = re.sub(r"\s+", " ", text).strip()

    # Step 6 — Capitalise first letter, leave rest unchanged
    if len(text) > 0:
        text = text[0].upper() + text[1:]

    return text


# ─────────────────────────────────────────────
# STEP 1 — Load the dataset
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Loading dataset...")
print("=" * 60)

df = pd.read_csv(INPUT_FILE, sep=";", on_bad_lines="skip")

print(f"  Original dataset shape : {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"  Columns found          : {list(df.columns)}\n")

# ─────────────────────────────────────────────
# STEP 2 — Auto-detect column names
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 2: Detecting column names...")
print("=" * 60)

col_map = {}
for col in df.columns:
    col_lower = col.strip().lower()
    if col_lower == "condition":
        col_map["condition"] = col
    elif col_lower in ["drugname", "drug_name", "drug name"]:
        col_map["drugName"] = col
    elif col_lower == "review":
        col_map["review"] = col
    elif col_lower == "rating":
        col_map["rating"] = col
    elif col_lower == "date":
        col_map["date"] = col
    elif col_lower in ["usefulcount", "useful_count", "useful count"]:
        col_map["usefulCount"] = col

print(f"  Detected column mapping: {col_map}\n")

if "condition" not in col_map:
    print("ERROR: Could not find a 'condition' column.")
    for c in df.columns:
        print(f"  - '{c}'")
    exit(1)

condition_col = col_map["condition"]
review_col    = col_map.get("review", None)

# ─────────────────────────────────────────────
# STEP 3 — Preview unique conditions
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 3: Unique conditions in dataset (top 20 shown)...")
print("=" * 60)

df[condition_col] = df[condition_col].astype(str).str.strip()
unique_conditions = df[condition_col].dropna().unique()

print(f"  Total unique conditions: {len(unique_conditions)}")
print(f"  Sample (first 20):")
for c in sorted(unique_conditions)[:20]:
    print(f"    - {c}")
print()

# ─────────────────────────────────────────────
# STEP 4 — Filter to target conditions only
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 4: Filtering to target conditions...")
print("=" * 60)

filtered_df = df[df[condition_col].isin(TARGET_CONDITIONS)].copy()

print(f"  Rows after filtering   : {filtered_df.shape[0]:,}")
print(f"  Condition distribution :")
print(filtered_df[condition_col].value_counts().to_string())
print()

if filtered_df.shape[0] == 0:
    print("WARNING: 0 rows matched! Showing ALL unique conditions:")
    for c in sorted(df[condition_col].unique()):
        print(f"  - '{c}'")
    exit(1)

# ─────────────────────────────────────────────
# STEP 5 — Missing values report
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 5: Missing values check (after filtering)...")
print("=" * 60)

missing     = filtered_df.isnull().sum()
missing_pct = (filtered_df.isnull().sum() / len(filtered_df) * 100).round(2)
missing_report = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
print(missing_report.to_string())
print()

# ─────────────────────────────────────────────
# STEP 6 — Drop rows with missing critical values
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 6: Dropping rows with missing critical values...")
print("=" * 60)

critical_cols = [v for k, v in col_map.items()
                 if k in ["condition", "review", "rating", "drugName"]]

before = len(filtered_df)
filtered_df.dropna(subset=critical_cols, inplace=True)
after  = len(filtered_df)
print(f"  Rows removed  : {before - after}")
print(f"  Rows remaining: {after:,}")
print()

# ─────────────────────────────────────────────
# STEP 7 — Remove duplicate rows
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 7: Removing duplicate rows...")
print("=" * 60)

before = len(filtered_df)
filtered_df.drop_duplicates(inplace=True)
after  = len(filtered_df)
print(f"  Duplicates removed : {before - after}")
print(f"  Rows remaining     : {after:,}")
print()

# ─────────────────────────────────────────────
# STEP 8 — Clean review column
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 8: Cleaning review text...")
print("=" * 60)

if review_col:
    print("  Before cleaning (sample review):")
    print(f"    {str(filtered_df[review_col].iloc[0])[:250]}")
    print()

    filtered_df[review_col] = filtered_df[review_col].apply(clean_review)

    print("  After cleaning (same review):")
    print(f"    {str(filtered_df[review_col].iloc[0])[:250]}")
    print()

    capital_count = filtered_df[review_col].dropna().apply(
        lambda x: x[0].isupper() if len(x) > 0 else False
    ).sum()
    total = len(filtered_df)
    print(f"  Reviews starting with capital letter: {capital_count:,} / {total:,}")
else:
    print("  WARNING: review column not found — skipping text cleaning.")
print()

# ─────────────────────────────────────────────
# STEP 9 — Save filtered and cleaned dataset
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 9: Saving filtered and cleaned dataset...")
print("=" * 60)

filtered_df.to_csv(OUTPUT_FILE, index=False)
print(f"  Saved to   : {OUTPUT_FILE}")
print(f"  Final shape: {filtered_df.shape[0]:,} rows x {filtered_df.shape[1]} columns")
print()
print("Done! Use 'drug_reviews_filtered.csv' for Task 2 onwards.")
print("=" * 60)