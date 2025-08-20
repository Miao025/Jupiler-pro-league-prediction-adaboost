# Jupiler Pro League Prediction

This project predicts the outcome of Belgian Jupiler Pro League (Home win, Draw, Away win) using historical match data and Ada boost classifier with a Decision Tree classifier as the base estimator. 

## Project Structure
```
├── train.py
├── predict.py
├── README.md
├── requirements.txt
├── data/
│   └── dataset.csv
├── model/
│   └── model.pkl
└── utils/
    ├── pipeline_AdaBoost.py
    └── feature_engineering.py
```
## Data Format

The dataset `data/dataset.csv` have columns:
```
Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR
```
- `Date`: Match date (YYYY-MM-DD)
- `HomeTeam`: Home team name
- `AwayTeam`: Away team name
- `FTHG`: Full-time home goals
- `FTAG`: Full-time away goals
- `FTR`: Full-time result (`H`=Home win, `D`=Draw, `A`=Away win)

## How It Works

**1. Data Preprocessing:**  
- Historical match results from season 2019/2020 to the first week of season 2025/2026 are stored in `data/dataset.csv`.
- Feature engineering is performed using `utils/feature_engineering.py`:
  - The raw match data from `data/dataset.csv` is first cleaned and sorted by date.
  - The `add_h2h_rolling_perf` function computes rolling, weighted averages of head-to-head points for each team-opponent pair, capturing recent performance trends. Special handling is included for very weak teams (e.g., RAAL La Louviere) and for matches with no prior history.
  - The resulting features, `HomeTeam_H2H_Avgpoints` and `AwayTeam_H2H_Avgpoints`, are added to the dataset.
  - The `add_season` function assigns a season label to each match based on its date.
- Categorical variables (team names) and numerical features are prepared for modeling.

**2. Modeling and Training:**

- The modeling pipeline is defined in `utils/pipeline_AdaBoost.py`:
  - Numerical features (`HomeTeam_H2H_Avgpoints`, `AwayTeam_H2H_Avgpoints`) are standardized using `StandardScaler`.
  - Categorical features (`HomeTeam`, `AwayTeam`) are one-hot encoded.
  - An `AdaBoostClassifier` with 2000 estimators and a learning rate of 0.1 is used as the core model, with a `DecisionTreeClassifier` as the base estimator and exponential loss as the training metric.
- **Probability Calibration:** To improve the reliability of predicted probabilities (we care about the brier score), the model's outputs are calibrated using isotonic regression, ensuring that the predicted probabilities better reflect actual outcomes.
- The calibrated model is trained on 2019-2024 seasons and evaluated on remaining matches in `train.py` using a time-series split to respect the chronological order of matches. Brier score and full classification report for 3 classes are printed for review.
- The model is retrained and calibrated on all matches and saved to `model/model.pkl`.

**3. Prediction:**
- To predict the outcome probabilities for a new match, the `get_pred` function in `predict.py` is used:
  - The new match (with specified date, home team, and away team) is temporarily inserted into the historical dataset.
  - Feature engineering is applied to the combined data, ensuring the new match receives the same rolling head-to-head statistics as the training data.
  - The trained and calibrated model (`model/model.pkl`) is loaded to predict the probabilities for Home win, Draw, and Away win.
- Run `predict.py` to print out the predictions of the new match.

## Installation
**1. Clone and navigate to the repo:**
```cli
git clone https://github.com/Miao025/Jupiler-pro-league-prediction-adaboost

cd Jupiler-pro-league-prediction-adaboost
```

**2. Create and activate a virtual environment:**
```
conda create --name <your-env>
conda activate <your-env>
```

**3. Install dependencies:**
```
pip install -r requirements.txt
```

## Usage
Edit and run `predict.py` to predict any future match:
```python
# Example use
H,D,A = get_pred(Date="2025-08-08",HomeTeam="St Truiden",AwayTeam="Dender")
print(f"Probability of Hometeam win: {H:.2}, Draw: {D:.2}, Awayteam win: {A:.2}")

# Example output
Probability of Hometeam win: 0.36, Draw: 0.26, Awayteam win: 0.38
```

## Contributor
Miao

## References
[AdaBoostClassifier Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html)