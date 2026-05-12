import pandas as pd

# Load your filtered data
df = pd.read_csv("drug_reviews_filtered.csv")

# 1. Sort the data to see the "TikTok Stars" (High UsefulCounts)
top_reviews = df.sort_values(by='usefulCount', ascending=False).head(10)

# 2. Calculate a simple "Cut-off" point 
# We'll define an outlier as any review with more votes than 95% of other reviews
cut_off = df['usefulCount'].quantile(0.95)

# 3. Identify the outliers
outliers = df[df['usefulCount'] > cut_off]

print("--- SIMPLE DATA HEALTH CHECK ---")
print(f"Total reviews analyzed: {len(df)}")
print(f"Most reviews have fewer than {int(cut_off)} 'Useful' votes.")
print(f"We found {len(outliers)} 'Extreme' reviews that are way above that number.")
print("\n--- TOP 3 MOST EXTREME REVIEWS ---")
print(top_reviews[['drugName', 'condition', 'usefulCount']].head(3).to_string(index=False))