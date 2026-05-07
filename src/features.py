import pandas as pd

def add_temporal_features(df):
    df = df.copy()
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['month'] = df['Date'].dt.month
    df['year'] = df['Date'].dt.year
    df['week_of_year'] = df['Date'].dt.isocalendar().week.astype(int)
    return df

def add_lag_features(df, lags=[1, 7, 30]):
    df = df.copy()
    for lag in lags:
        df[f'lag_{lag}'] = df.groupby('State')['Total'].shift(lag)
    return df

def add_rolling_features(df, windows=[7, 30]):
    df = df.copy()
    for window in windows:
        # Use transform to ensure rolling is per state and doesn't leak across boundaries
        df[f'rolling_mean_{window}'] = df.groupby('State')['Total'].transform(lambda x: x.shift(1).rolling(window=window, min_periods=1).mean())
        df[f'rolling_std_{window}'] = df.groupby('State')['Total'].transform(lambda x: x.shift(1).rolling(window=window, min_periods=1).std())
    return df

def create_feature_pipeline(df):
    df = add_temporal_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    return df.dropna()
