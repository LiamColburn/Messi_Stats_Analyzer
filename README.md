# Predicting the Next Messi

ECE 225A Final Project. How statistically rare was Lionel Messi, and can we predict which
young attackers will have elite careers?

## Data
FBref Big 5 European leagues *Player Standard Stats*, 2000-01 to 2025-26
(https://fbref.com/en/comps/Big5/stats/players/Big-5-European-Leagues-Stats).
Raw season exports are in `data_unclean/`; cleaned files are written to `data/`.

## Notebooks (run in this order)
| Notebook | What it does |
|---|---|
| `load_clean_data.ipynb` | Combines 26 season files, fixes headers and names, merges mid-season transfers by FBref ID and season, adds per-90 stats. Writes `data/player_stats.csv`. |
| `make_early_career_df.ipynb` | Builds the young-attacker dataset (ages 16 to 22). Writes `data/young_player_stats.csv`. |
| `messi_stat_analysis.ipynb` | **Part 1:** Messi's 2011-12 and career z-scores, confidence intervals, normal tails and Chebyshev bounds. |
| `predicting_the_next_goat.ipynb` | **Part 2:** age-cohort z-scores, robustness check, multivariate normal fit and Mahalanobis distance (most extreme young seasons). |
| `ml_models.ipynb` | **Part 3:** elite-career classifiers (logistic regression, Naive Bayes, KNN, decision tree, random forest, neural network), 5-fold CV AUC, and calibrated predictions for current players aged 20 or under. |

## Requirements
```
python >= 3.10
pandas numpy scipy matplotlib seaborn scikit-learn unidecode jupyter
```
Install with `pip install pandas numpy scipy matplotlib seaborn scikit-learn unidecode jupyter`.

## Key results
- Messi's 2011-12 G+A per 90 was $z = 5.60$ above the average Big 5 attacker; career NPG+A per 90 $z = 5.43$.
- Random forest predicts elite careers with CV AUC 0.817 using ages 18 to 22, but only 0.64 using ages 18 to 20.
- Top current prospects: Kroupi, Diomande, Endrick, Yamal, Touré.

## Author
Liam Colburn
