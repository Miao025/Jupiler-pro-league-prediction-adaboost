import pandas as pd
from utils.feature_engineering import add_season, add_h2h_rolling_perf
from utils.pipeline_AdaBoost import pipeline_adaboost
from sklearn.metrics import brier_score_loss,classification_report
from sklearn.model_selection import TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV
import joblib

# Load data
df_raw = pd.read_csv("data/dataset.csv")

# Feature engineering
df = add_h2h_rolling_perf(df_raw, rolling_window=3)

# Drop null rows
df = df.dropna()

# Prepare pipeline
pipe = pipeline_adaboost()

# Prepare train set on 2019-2024 seasons, test set on 2024-2026 seasons
df_t = add_season(df)
train_df = df_t[df_t['Season'].isin(['2019/2020', '2020/2021', '2021/2022','2022/2023','2023/2024'])]
test_df = df_t[df_t['Season'].isin(['2024/2025', '2025/2026'])]
X_train = train_df.drop(columns=['FTR'])
y_train = train_df['FTR']
X_test = test_df.drop(columns=['FTR'])
y_test = test_df['FTR']

# Train and calibrate
pipe.fit(X_train, y_train)
tscv = TimeSeriesSplit(n_splits=5)
calibrated = CalibratedClassifierCV(
    estimator=pipe,
    method='isotonic',
    cv=tscv
)
calibrated.fit(X_train, y_train)

# Test and get results report
# Brier score
y_proba = calibrated.predict_proba(X_test)
brier = brier_score_loss(y_test, y_proba)
print(f"brier score: {brier:.4f}")
# Full classification report
y_pred = calibrated.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred, labels=['H', 'D', 'A']))

# Retrain on full dataset and save the model
X_train = df.drop(columns=['FTR'])
y_train = df['FTR']
pipe.fit(X_train, y_train)
tscv = TimeSeriesSplit(n_splits=5)
calibrated = CalibratedClassifierCV(
    estimator=pipe,
    method='isotonic',
    cv=tscv
)
calibrated.fit(X_train, y_train)
joblib.dump(calibrated, "model/model.pkl")