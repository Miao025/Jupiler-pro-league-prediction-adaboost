from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV

def pipeline_adaboost():
    pipe = Pipeline([
        ('preprocess', ColumnTransformer([
            ('num',Pipeline([('scaler', StandardScaler())]), ['HomeTeam_H2H_Avgpoints', 'AwayTeam_H2H_Avgpoints']),
            ('cat', Pipeline([('onehot', OneHotEncoder(handle_unknown='ignore'))]), ['HomeTeam', 'AwayTeam'])
        ])),
        ('classifier', AdaBoostClassifier(
            n_estimators=2000,
            learning_rate=0.1,
            random_state=42))
        ])

    return pipe