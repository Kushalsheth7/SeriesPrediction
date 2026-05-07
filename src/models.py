import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import joblib
import os

class ModelTrainer:
    def __init__(self, target_col='Total', state_col='State'):
        self.target_col = target_col
        self.state_col = state_col
        self.scalers = {}
        self.best_models = {}

    def train_arima(self, train_df, test_df, state):
        state_train = train_df[train_df[self.state_col] == state].set_index('Date')[self.target_col]
        # Simplified order for faster execution in demo
        model = SARIMAX(state_train, order=(1,1,1), seasonal_order=(0,1,1,12)) 
        res = model.fit(disp=False)
        forecast = res.forecast(steps=len(test_df[test_df[self.state_col] == state]))
        return res, forecast

    def train_prophet(self, train_df, test_df, state):
        state_train = train_df[train_df[self.state_col] == state][['Date', self.target_col]]
        state_train.columns = ['ds', 'y']
        model = Prophet(weekly_seasonality=True, yearly_seasonality=True)
        model.fit(state_train)
        future = model.make_future_dataframe(periods=8, freq='W')
        forecast = model.predict(future)
        return model, forecast['yhat'].tail(8).values

    def train_xgboost(self, train_df, test_df, features):
        X_train = train_df[features]
        y_train = train_df[self.target_col]
        X_test = test_df[features]
        
        model = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        return model, preds

    def train_lstm(self, train_df, test_df, state, lookback=4):
        state_data = train_df[train_df[self.state_col] == state][self.target_col].values.reshape(-1, 1)
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(state_data)
        
        X, y = [], []
        for i in range(len(scaled_data) - lookback):
            X.append(scaled_data[i:i+lookback])
            y.append(scaled_data[i+lookback])
        X, y = np.array(X), np.array(y)
        
        model = Sequential([
            LSTM(32, activation='relu', input_shape=(lookback, 1)),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X, y, epochs=20, batch_size=8, verbose=0)
        
        # Forecast
        last_window = scaled_data[-lookback:].reshape(1, lookback, 1)
        forecasts = []
        curr_window = last_window
        for _ in range(8):
            pred = model.predict(curr_window, verbose=0)
            forecasts.append(pred[0,0])
            curr_window = np.append(curr_window[:, 1:, :], pred.reshape(1, 1, 1), axis=1)
        
        return model, scaler.inverse_transform(np.array(forecasts).reshape(-1, 1)).flatten()

    def evaluate(self, y_true, y_pred):
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        return rmse, mae
