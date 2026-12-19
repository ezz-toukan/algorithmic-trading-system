import logging

import pandas as pd
import yfinance as yf

from src.database_class import Database

logger = logging.getLogger(__name__)


class MarketData:
    COLUMNS = ["Date", "open", "high", "low", "close", "volume"]

    def __init__(self, db: Database):
        self.db = db

    def fetch_historical_data(self, ticker: str, period: str = "2y") -> pd.DataFrame:
        try:
            return yf.download(tickers=ticker, period=period, interval="1d",
                               auto_adjust=True, progress=False)
        except Exception:
            logger.exception("Failed to download %s", ticker)
            return pd.DataFrame()

    def clean_and_format(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        df = df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.reset_index()
        df.rename(columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }, inplace=True)

        df = df[self.COLUMNS].dropna(subset=["Date", "open", "high", "low", "close"]).copy()
        df["volume"] = df["volume"].fillna(0)
        return df

    def update_ticker_data(self, ticker: str, period: str = "2y") -> int:
        clean_df = self.clean_and_format(self.fetch_historical_data(ticker, period))

        if clean_df.empty:
            return 0

        self.db.save_market_data(clean_df, ticker)
        return len(clean_df)


if __name__ == "__main__":
    market = MarketData(Database())
    print(market.update_ticker_data("AAPL"))
