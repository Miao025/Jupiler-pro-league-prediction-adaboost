import pandas as pd
import numpy as np
import joblib
from utils.feature_engineering import add_h2h_rolling_perf

def get_pred(Date, HomeTeam, AwayTeam):
    # Read dataset
    df = pd.read_csv("data/dataset.csv")

    # Insert new match into dataset to get features
    X_raw = pd.DataFrame([{col: np.nan for col in df.columns}])
    X_raw['Date'] = Date
    X_raw['HomeTeam'] = HomeTeam
    X_raw['AwayTeam'] = AwayTeam

    df_full = pd.concat([X_raw, df], ignore_index=True)
    df = add_h2h_rolling_perf(df_full, rolling_window=3)

    # Retrive X
    X = df[(df['HomeTeam'] == HomeTeam) & (df['AwayTeam'] == AwayTeam)].tail(1)

    # Load model
    model = joblib.load("model/model.pkl")

    # Get prob
    probs = model.predict_proba(X)
    label_to_index = {label: idx for idx, label in enumerate(model.classes_)}
    prob_H = probs[0][label_to_index['H']]
    prob_D = probs[0][label_to_index['D']]
    prob_A = probs[0][label_to_index['A']]

    return prob_H, prob_D, prob_A

# Example use
H,D,A = get_pred(Date="2025-08-08",HomeTeam="St Truiden",AwayTeam="Dender")
print(f"Probability of Hometeam win: {H:.2}, Draw: {D:.2}, Awayteam win: {A:.2}")