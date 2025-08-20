import numpy as np
import pandas as pd


def add_h2h_rolling_perf(df, rolling_window):
    df_raw = df.copy().sort_values('Date').reset_index(drop=True)
    df_raw['rowid'] = df_raw.index

    # Prepare match-level team/opponent data
    home_df = df_raw[['rowid', 'Date', 'HomeTeam', 'AwayTeam', 'FTR', 'FTHG', 'FTAG']].copy()
    home_df['team'] = home_df['HomeTeam']
    home_df['opponent'] = home_df['AwayTeam']
    home_df['points'] = home_df['FTR'].map({'H': 3, 'D': 1, 'A': 0})
    home_df = home_df.rename(columns={'FTHG': 'goals_scored', 'FTAG': 'goals_conceded'})

    away_df = df_raw[['rowid', 'Date', 'HomeTeam', 'AwayTeam', 'FTR','FTAG', 'FTHG']].copy()
    away_df['team'] = away_df['AwayTeam']
    away_df['opponent'] = away_df['HomeTeam']
    away_df['points'] = away_df['FTR'].map({'A': 3, 'D': 1, 'H': 0})
    away_df = away_df.rename(columns={'FTAG': 'goals_scored', 'FTHG': 'goals_conceded'})

    # Combine
    matches = pd.concat([home_df, away_df], ignore_index=True)
    matches = matches.sort_values(['team', 'opponent', 'Date'])

    # Rolling performance
    # Custom function to compute rolling weighted average
    def compute_h2h_rolling_avg(group):
        group = group.reset_index(drop=True)
        h2h_avg = []
        
        for i in range(len(group)):
            if i == 0:
                # First match has no H2H history
                current_team = group['team'].iloc[i]
                current_opponent = group['opponent'].iloc[i]
                
                # Special handling for RAAL La Louviere (very weak team)
                if current_team == "RAAL La Louviere":
                    h2h_avg.append(0.0)  # Very low expected points
                elif current_opponent == "RAAL La Louviere":
                    h2h_avg.append(2.5)  # High expected points when playing against weak team
                else:
                    # Regular teams - use league average from past matches
                    current_date = group['Date'].iloc[i]
                    past_matches = matches[matches['Date'] < current_date]
                    
                    if len(past_matches) > 0:
                        league_avg = past_matches['points'].mean()
                        h2h_avg.append(league_avg)
                    else:
                        h2h_avg.append(1.5)  # Neutral for very first match
            else:
                # Get historical matches (all matches before current one)
                historical_points = group['points'].iloc[:i]
                
                # Determine how many matches to use (min of available matches or rolling_window)
                n_matches = min(len(historical_points), rolling_window)
                
                if n_matches == 0:
                    h2h_avg.append(np.nan)
                else:
                    # Take the most recent n_matches
                    recent_points = historical_points.iloc[-n_matches:]
                    
                    # Create weights: 1, 2, 3, ... n_matches (most recent gets highest weight)
                    weights = np.arange(1, n_matches + 1)
                    weights = weights / weights.sum()  # normalize
                    
                    # Compute weighted average
                    weighted_avg = np.dot(recent_points.values, weights)
                    h2h_avg.append(weighted_avg)
        
        group['h2h_avg_points'] = h2h_avg
        return group
    
    # Apply the rolling calculation for each team-opponent pair
    matches = matches.groupby(['team', 'opponent']).apply(compute_h2h_rolling_avg).reset_index(drop=True)

    # Split back into home/away sets for merging
    home_h2h = matches[matches['team'] == matches['HomeTeam']][['rowid'] + ['h2h_avg_points']]
    away_h2h = matches[matches['team'] == matches['AwayTeam']][['rowid'] + ['h2h_avg_points']]

    # Merge back into original df
    df_enriched = df_raw.merge(home_h2h, on='rowid', how='left').rename(columns=lambda x: x.replace('h2h_avg_', 'HomeTeam_H2H_Avg'))
    df_enriched = df_enriched.merge(away_h2h, on='rowid', how='left').rename(columns=lambda x: x.replace('h2h_avg_', 'AwayTeam_H2H_Avg'))

    # Keep the features needed
    df_enriched_clean = df_enriched[['Date', 'HomeTeam', 'AwayTeam', 'HomeTeam_H2H_Avgpoints', 'AwayTeam_H2H_Avgpoints', 'FTR']]

    return df_enriched_clean


def add_season(df):
    df['Date'] = pd.to_datetime(df['Date'])
    def get_season(date):
        if pd.Timestamp('2024-07-26') <= date <= pd.Timestamp('2025-05-29'):
            return '2024/2025'
        elif pd.Timestamp('2023-07-28') <= date <= pd.Timestamp('2024-06-02'):
            return '2023/2024'
        elif pd.Timestamp('2022-07-22') <= date <= pd.Timestamp('2023-04-23'):
            return '2022/2023'
        elif pd.Timestamp('2021-07-23') <= date <= pd.Timestamp('2022-04-10'):
            return '2021/2022'
        elif pd.Timestamp('2020-08-08') <= date <= pd.Timestamp('2021-04-18'):
            return '2020/2021'
        elif pd.Timestamp('2019-07-26') <= date <= pd.Timestamp('2020-03-07'):
            return '2019/2020'
        else:
            return '2025/2026'

    df['Season'] = df['Date'].apply(get_season)
    return df