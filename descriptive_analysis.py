
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, kruskal

# ─────────────────────────────────────────────
# Load filtered dataset
# ─────────────────────────────────────────────
df = pd.read_csv("drug_reviews_filtered.csv")
print("=" * 60)
print("Dataset loaded")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. Frequency Distribution
# ─────────────────────────────────────────────
print("\n1. FREQUENCY DISTRIBUTION")
print("-" * 40)
print("Reviews per condition:")
print(df['condition'].value_counts().to_string())

print("\nRating distribution (all conditions):")
print(df['rating'].value_counts().sort_index().to_string())

# ─────────────────────────────────────────────
# 2. Central Tendency & Dispersion per condition
# ─────────────────────────────────────────────
print("\n2. CENTRAL TENDENCY & DISPERSION (rating by condition)")
print("-" * 40)
stats = df.groupby('condition')['rating'].agg(
    Count='count',
    Mean='mean',
    Median='median',
    Std='std',
    Variance='var',
    Min='min',
    Max='max'
).round(2)
print(stats.to_string())

print("\n3. CENTRAL TENDENCY & DISPERSION (usefulCount by condition)")
print("-" * 40)
stats2 = df.groupby('condition')['usefulCount'].agg(
    Count='count',
    Mean='mean',
    Median='median',
    Std='std',
    Min='min',
    Max='max',
    Q1=lambda x: x.quantile(0.25),
    Q3=lambda x: x.quantile(0.75)
).round(2)
print(stats2.to_string())

# ─────────────────────────────────────────────
# 3. Skewness & Kurtosis
# ─────────────────────────────────────────────
print("\n4. SKEWNESS & KURTOSIS")
print("-" * 40)
for col in ['rating', 'usefulCount']:
    skew = df[col].skew()
    kurt = df[col].kurtosis()
    print(f"  {col}: Skewness = {skew:.3f}, Kurtosis = {kurt:.3f}")

# ─────────────────────────────────────────────
# 4. Spearman Correlation
# ─────────────────────────────────────────────
print("\n5. SPEARMAN CORRELATION (rating vs usefulCount)")
print("-" * 40)
corr, p_val = spearmanr(df['rating'], df['usefulCount'])
print(f"  Spearman r = {corr:.4f},  p-value = {p_val:.4f}")
if p_val < 0.05:
    print("  Result: Statistically significant correlation (p < 0.05)")
else:
    print("  Result: No statistically significant correlation (p >= 0.05)")

# ─────────────────────────────────────────────
# 5. Kruskal-Wallis Test
# ─────────────────────────────────────────────
print("\n6. KRUSKAL-WALLIS TEST (rating differences across conditions)")
print("-" * 40)
groups = [group['rating'].values for _, group in df.groupby('condition')]
stat, p_val = kruskal(*groups)
print(f"  H-statistic = {stat:.4f},  p-value = {p_val:.6f}")
if p_val < 0.05:
    print("  Result: Significant difference in ratings across conditions (p < 0.05)")
else:
    print("  Result: No significant difference in ratings across conditions")

# ─────────────────────────────────────────────
# 6. Review Length Analysis
# ─────────────────────────────────────────────
print("\n7. REVIEW LENGTH ANALYSIS (word count by condition)")
print("-" * 40)
df['review_length'] = df['review'].astype(str).str.split().str.len()
length_stats = df.groupby('condition')['review_length'].agg(
    Mean='mean',
    Median='median',
    Std='std',
    Min='min',
    Max='max'
).round(2)
print(length_stats.to_string())

print("\n" + "=" * 60)
print("Descriptive analysis complete.")
print("=" * 60)
