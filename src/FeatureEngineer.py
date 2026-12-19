import pandas as pd
import numpy as np
import ta

class FeatureEngineer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        if "date" in self.df.columns:
            self.df["date"] = pd.to_datetime(self.df["date"])
            self.df = self.df.sort_values("date").reset_index(drop=True)
    def build_features(self,df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["daily_return"] = df["close"].pct_change()
        df["volatility"] = df["daily_return"].rolling(window=20).std()
        df["sma_20"] = df["close"].rolling(window=20).mean()
        df["sma_50"] = df["close"].rolling(window=50).mean()
        df["sma_200"] = df["close"].rolling(window=200).mean()
        df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
        df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
        df["ema_200"] = df["close"].ewm(span=200, adjust=False).mean()
        df["RSI"] = ta.momentum.RSIIndicator(df["close"], window=14).rsi()
        macd = ta.trend.MACD(df["close"])
        df["macd"] = macd.macd()
        df["macd_signal"] = macd.macd_signal()
        df["macd_diff"] = macd.macd_diff()
        bb = ta.volatility.BollingerBands(df["close"], window=20, window_dev=2)
        df["bb_high"] = bb.bollinger_hband()
        df["bb_low"] = bb.bollinger_lband()
        df["bb_width"] = bb.bollinger_wband()
        df["bb_pband"] = bb.bollinger_pband()
        df["atr"] = ta.volatility.AverageTrueRange(
            df["high"], df["low"], df["close"], window=14
                ).average_true_range()
        df["obv"] = ta.volume.OnBalanceVolumeIndicator(df["close"], df["volume"]).on_balance_volume()
        df["volume_sma_20"] = df["volume"].rolling(window=20).mean()
        df["volume_ratio"] = df["volume"] / df["volume_sma_20"]
        df["close_to_sma20"] = (df["close"] / df["sma_20"]) - 1
        df["close_to_sma50"] = (df["close"] / df["sma_50"]) - 1
        df["sma20_to_sma50"] = (df["sma_20"] / df["sma_50"]) - 1
        df["high_low_spread"] = (df["high"] - df["low"]) / df["close"]
        df["close_open_spread"] = (df["close"] - df["open"]) / df["open"]
        df["return_lag_1"] = df["daily_return"].shift(1)
        df["return_lag_2"] = df["daily_return"].shift(2)
        df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)
        df = df.dropna().reset_index(drop=True)
        return df
    def get_latest_row(self) -> pd.DataFrame:
        return self.df.iloc[[-1]].copy()
    def get_training_data(self) -> pd.DataFrame:
        df_train = self.df.copy()
        df_train["target"] = (df_train["close"].shift(-1) > df_train["close"]).astype(int)
        return df_train.dropna().reset_index(drop=True)
    def add_time_features(self) -> None:
        self.df["day_of_week"] = self.df["date"].dt.dayofweek
        self.df["month"] = self.df["date"].dt.month
#هي الميثود بتشغلهم بالترتيب 
    def build_all_features(self) -> pd.DataFrame:
        self.add_moving_averages()
        self.add_momentum_and_volatility()
        self.add_volume_features()
        self.add_price_ratios_and_lags()
        self.add_time_features()
        return self.df
    def get_feature_columns(self) -> list:
        excluded = ["date", "ticker", "open", "high", "low", "close", "volume", "target"]
        return [col for col in self.df.columns if col not in excluded]
    #هذول عشان ما ادخلهم بالتدريب