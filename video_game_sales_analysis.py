"""
Video Game Sales Analysis — Sprint 6
TripleTen Data Science Bootcamp · Exploratory Data Analysis
Completed: July 20, 2025

Analyst: Viet Nguyen
Objective: Analyze historical video game sales data for Ice (online retailer)
to identify patterns that drive commercial success and inform 2017 advertising campaigns.
"""

# ── Phase 1: Import Libraries & Load Data ─────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind

df_games = pd.read_csv('/datasets/games.csv', sep=',')
pd.set_option('display.max_rows', 100)
pd.set_option('display.max_columns', None)

print("Shape:", df_games.shape)
df_games.info(show_counts=True)
df_games.head(10)


# ── Phase 2: Data Cleaning & Preparation ──────────────────────────────────────

# Standardize column names to lowercase
df_games.columns = df_games.columns.str.lower()

# Convert year to numeric (handles missing/NaN)
df_games['year_of_release'] = pd.to_numeric(df_games['year_of_release'], errors='coerce')

# User Score contains 'tbd' strings — replace with NaN then cast to float
df_games['user_score'] = pd.to_numeric(
    df_games['user_score'].replace('tbd', np.nan), errors='coerce'
)

# Calculate total sales across all regions
df_games['total_sales'] = (
    df_games['na_sales'] + df_games['eu_sales'] +
    df_games['jp_sales'] + df_games['other_sales']
)

# Check for duplicates
print("Duplicates:", df_games.duplicated().sum())

# Missing value summary
print("\nMissing values:")
print(df_games.isnull().sum())


# ── Phase 3: Sales Trends & Choosing the Analysis Window ──────────────────────

# Game releases by year
games_per_year = df_games['year_of_release'].value_counts().sort_index()

plt.figure(figsize=(12, 6))
plt.bar(games_per_year.index, games_per_year.values, color='steelblue', alpha=0.8)
plt.title('Distribution of Game Releases by Year', fontsize=14)
plt.xlabel('Year of Release')
plt.ylabel('Number of Games Released')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Total sales by year
yearly_sales = df_games.groupby('year_of_release')['total_sales'].sum()
print("\nTotal sales by year (top 10):")
print(yearly_sales.sort_values(ascending=False).head(10))

# Filter to relevant window for 2017 planning (2013–2016)
df_recent = df_games[df_games['year_of_release'].between(2013, 2016)].copy()
print(f"\nGames in 2013-2016 window: {len(df_recent)}")


# ── Phase 4: Platform Analysis ────────────────────────────────────────────────

# Platforms with at least 10 games in the recent window
platform_counts = df_recent['platform'].value_counts()
popular_platforms = platform_counts[platform_counts >= 10].index
df_filtered = df_recent[df_recent['platform'].isin(popular_platforms)]

# Box plot of sales by platform
plt.figure(figsize=(14, 8))
df_filtered.boxplot(column='total_sales', by='platform', figsize=(14, 8))
plt.title('Total Sales by Platform (2013–2016)')
plt.suptitle('')
plt.xlabel('Platform')
plt.ylabel('Total Sales (millions USD)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# PS4 deep-dive
df_ps4 = df_recent[df_recent['platform'] == 'PS4']
print("\n── PS4 Summary (2013–2016) ──")
print(f"Games released:     {len(df_ps4)}")
print(f"Total global sales: {df_ps4['total_sales'].sum():.2f}M USD")
print(f"Mean sales/game:    {df_ps4['total_sales'].mean():.2f}M USD")
print(f"Median sales/game:  {df_ps4['total_sales'].median():.2f}M USD")
print(f"NA sales:           {df_ps4['na_sales'].sum():.2f}M USD")
print(f"EU sales:           {df_ps4['eu_sales'].sum():.2f}M USD")
print(f"JP sales:           {df_ps4['jp_sales'].sum():.2f}M USD")
print(f"Avg critic score:   {df_ps4['critic_score'].mean():.2f}")
print(f"Avg user score:     {df_ps4['user_score'].mean():.2f}")

# Market share by platform
platform_sales = df_recent.groupby('platform')['total_sales'].sum()
total_recent_sales = platform_sales.sum()
market_share = (platform_sales / total_recent_sales * 100).sort_values(ascending=False)
print("\nMarket share by platform (2013–2016):")
print(market_share.head(10).round(1))


# ── Phase 5: Review Scores vs. Total Sales ────────────────────────────────────

# Filter to records with critic scores
df_scored = df_recent.dropna(subset=['critic_score'])

# Scatter: Critic Score vs Total Sales
plt.figure(figsize=(10, 6))
plt.scatter(df_scored['critic_score'], df_scored['total_sales'], alpha=0.4, s=20)
plt.title('Critic Score vs. Total Sales (2013–2016)')
plt.xlabel('Critic Score')
plt.ylabel('Total Sales (millions USD)')
plt.tight_layout()
plt.show()

# Correlation: Critic Score
critic_corr = df_scored['critic_score'].corr(df_scored['total_sales'])
print(f"\nCritic Score vs. Total Sales correlation: {critic_corr:.4f}")

# Correlation: User Score
df_user_scored = df_recent.dropna(subset=['user_score', 'total_sales'])
user_corr = df_user_scored['user_score'].corr(df_user_scored['total_sales'])
print(f"User Score vs. Total Sales correlation:   {user_corr:.4f}")


# ── Phase 6: Regional User Profiles ──────────────────────────────────────────

# Genre breakdown by region
regions = {
    'NA': 'na_sales',
    'EU': 'eu_sales',
    'JP': 'jp_sales'
}

for region_name, region_col in regions.items():
    genre_sales = df_recent.groupby('genre')[region_col].sum().sort_values(ascending=False)
    total = genre_sales.sum()
    genre_pct = (genre_sales / total * 100).round(2)
    print(f"\n── {region_name} Genre Market Share ──")
    print(genre_pct.head(5))

# Platform breakdown by region
print("\n── Top Platforms by Region (2013–2016) ──")
for region_name, region_col in regions.items():
    platform_sales = df_recent.groupby('platform')[region_col].sum().sort_values(ascending=False)
    print(f"\n{region_name} top 5:")
    print(platform_sales.head(5))


# ── Phase 7: Statistical Hypothesis Testing ───────────────────────────────────

alpha = 0.05

# ── Hypothesis 1: Xbox One vs. PC average user ratings ──
# H₀: Average user ratings for Xbox One and PC are the same
# H₁: Average user ratings for Xbox One and PC are different (two-tailed)

xone_ratings = df_games[df_games['platform'] == 'XOne']['user_score'].dropna()
pc_ratings   = df_games[df_games['platform'] == 'PC']['user_score'].dropna()

tstat1, pval1 = ttest_ind(xone_ratings, pc_ratings, equal_var=False)  # Welch's t-test

print("\n── Hypothesis 1: Xbox One vs. PC User Ratings ──")
print(f"XOne: n={len(xone_ratings)}, mean={xone_ratings.mean():.4f}")
print(f"PC:   n={len(pc_ratings)},   mean={pc_ratings.mean():.4f}")
print(f"t-statistic: {tstat1:.4f}")
print(f"p-value:     {pval1:.4f}")
if pval1 < alpha:
    print(f"Result: REJECT H₀ (p={pval1:.4f} < α={alpha})")
    print("Conclusion: Average user ratings for Xbox One and PC are statistically different.")
else:
    print(f"Result: FAIL TO REJECT H₀ (p={pval1:.4f} >= α={alpha})")

# ── Hypothesis 2: Action vs. Sports average user ratings ──
# H₀: Average user ratings for Action and Sports genres are the same
# H₁: Average user ratings for Action and Sports genres are different (two-tailed)

action_ratings = df_games[df_games['genre'] == 'Action']['user_score'].dropna()
sports_ratings = df_games[df_games['genre'] == 'Sports']['user_score'].dropna()

tstat2, pval2 = ttest_ind(action_ratings, sports_ratings, equal_var=False)  # Welch's t-test

print("\n── Hypothesis 2: Action vs. Sports User Ratings ──")
print(f"Action: n={len(action_ratings)}, mean={action_ratings.mean():.4f}")
print(f"Sports: n={len(sports_ratings)}, mean={sports_ratings.mean():.4f}")
print(f"t-statistic: {tstat2:.4f}")
print(f"p-value:     {pval2:.4f}")
if pval2 < alpha:
    print(f"Result: REJECT H₀ (p={pval2:.4f} < α={alpha})")
else:
    print(f"Result: FAIL TO REJECT H₀ (p={pval2:.4f} >= α={alpha})")
    print("Conclusion: No statistically significant difference between Action and Sports user ratings.")

print("\n── Analysis complete. See portfolio for full findings and recommendations. ──")
