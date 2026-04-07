# Video Game Sales Analysis — Sprint 6

![Demo](https://viet-in-tech.github.io/video-game-sales-demo.gif)

**TripleTen Data Science Bootcamp · Sprint 6 — Exploratory Data Analysis**
**Completed:** July 20, 2025

## Project Overview

Analyzed 16,715 historical video game records to identify the patterns that drive commercial success for **Ice**, an online game retailer. The goal: build a data-backed 2017 advertising strategy from the ground up.

**[View full project write-up on portfolio →](https://viet-in-tech.github.io/video-game-sales-analysis.html)**

## Key Questions Answered

- Which platforms and genres are worth advertising on for 2017?
- How do regional preferences differ between North America, Europe, and Japan?
- Do critic scores or user review scores actually predict commercial performance?
- Are there statistically significant differences in how players rate games across platforms and genres?

## Key Findings

| Finding | Detail |
|---|---|
| Top platform (2013–2016) | PS4 — 28.9% market share, ~311M USD in global sales |
| Critic Score vs. Sales | Correlation = **+0.31** (moderate positive) |
| User Score vs. Sales | Correlation ≈ **0.00** (no meaningful relationship) |
| Japan top genre | Role-Playing (30.32% market share) |
| NA/EU top genres | Action, Sports, Shooter (>50% combined) |
| H1: Xbox One vs. PC ratings | **Reject H₀** — t = −4.67, p ≈ 0.000 (statistically different) |
| H2: Action vs. Sports ratings | **Fail to reject H₀** — t = 1.79, p = 0.074 (no significant difference) |

## Dataset

- **Source:** `/datasets/games.csv` (TripleTen platform)
- **Records:** 16,715 games
- **Columns:** Name, Platform, Year_of_Release, Genre, NA_sales, EU_sales, JP_sales, Other_sales, Critic_Score, User_Score, Rating
- **Analysis window:** 2013–2016 (most relevant for 2017 planning)

## Tech Stack

```
Python 3 · Pandas · NumPy · Matplotlib · Seaborn · SciPy (ttest_ind)
```

## Notebook Structure

| Phase | Description |
|---|---|
| 1 | Import libraries and load data |
| 2 | Data cleaning and type conversion |
| 3 | Sales trends and time window selection |
| 4 | Platform analysis and sales by platform |
| 5 | Review scores vs. total sales (correlation) |
| 6 | Regional user profiles (NA, EU, JP) |
| 7 | Statistical hypothesis testing (2 t-tests) |

## Advertising Recommendations for 2017

1. **Focus PS4 and Xbox One campaigns in NA and EU** — dominant platforms in both Western markets
2. **Build a separate Japan strategy around 3DS and RPG titles** — Japan's market requires a distinct approach
3. **Prioritize multi-platform titles** — they consistently outsell exclusives
4. **Feature critic scores in promotions** — r = +0.31 correlation with sales; user scores have none
5. **Target E/T-rated titles for broadest reach** — largest addressable market

## Author

**Viet Nguyen** · [Portfolio](https://viet-in-tech.github.io) · [LinkedIn](https://linkedin.com/in/vietnguyenstem)
