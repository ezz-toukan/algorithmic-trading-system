import pandas as pd
from sqlalchemy import create_engine, text

from src.config import DB_PATH


class Database:
    def __init__(self, db_name: str = f"sqlite:///{DB_PATH}"):
        self.engine = create_engine(db_name)
        self.create_tables()

    def create_tables(self):
        with self.engine.begin() as conn:
            conn.execute(text("PRAGMA journal_mode=WAL;"))
            conn.execute(text("PRAGMA foreign_keys = ON;"))
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS mar_trades (
                    Date TEXT NOT NULL,
                    open REAL NOT NULL,
                    close REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    volume REAL NOT NULL,
                    Ticker TEXT NOT NULL,
                    PRIMARY KEY (Date, Ticker)
                )
            """))
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS positions (
                    Date TEXT,
                    Ticker TEXT,
                    Signal TEXT,
                    Confidence REAL,
                    PRIMARY KEY (Date, Ticker),
                    FOREIGN KEY (Date, Ticker) REFERENCES mar_trades(Date, Ticker)
                )
            """))
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS signals_log (
                    symbol TEXT,
                    date TEXT,
                    signal TEXT,
                    trend TEXT,
                    price REAL,
                    PRIMARY KEY (symbol, date)
                )
            """))
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT UNIQUE NOT NULL,
                    is_active INTEGER DEFAULT 1
                )
            """))

    def save_market_data(self, df: pd.DataFrame, ticker: str):
        data = df[["Date", "open", "close", "high", "low", "volume"]].copy()
        data["Date"] = pd.to_datetime(data["Date"]).dt.strftime("%Y-%m-%d")
        data["Ticker"] = ticker
        records = data.to_dict(orient="records")

        query = text("""
            INSERT OR REPLACE INTO mar_trades (Date, Ticker, open, close, high, low, volume)
            VALUES (:Date, :Ticker, :open, :close, :high, :low, :volume)
        """)
        with self.engine.begin() as conn:
            conn.execute(query, records)

    def load_market_data(self, ticker: str) -> pd.DataFrame:
        query = text("SELECT * FROM mar_trades WHERE Ticker = :ticker ORDER BY Date ASC")
        df = pd.read_sql(query, self.engine, params={"ticker": ticker})
        df["Date"] = pd.to_datetime(df["Date"])
        return df.set_index("Date").drop(columns=["Ticker"])

    def save_positions(self, df: pd.DataFrame):
        records = df[["Date", "Ticker", "Signal", "Confidence"]].to_dict(orient="records")

        query = text("""
            INSERT OR REPLACE INTO positions (Date, Ticker, Signal, Confidence)
            VALUES (:Date, :Ticker, :Signal, :Confidence)
        """)
        with self.engine.begin() as conn:
            conn.execute(query, records)

    def get_latest_predictions(self, limit: int = 10) -> pd.DataFrame:
        query = text("SELECT * FROM positions ORDER BY Date DESC LIMIT :limit")
        return pd.read_sql(query, self.engine, params={"limit": limit})

    def save_signals(self, results: list) -> None:
        if not results:
            return
        query = text("""
            INSERT OR REPLACE INTO signals_log (symbol, date, signal, trend, price)
            VALUES (:symbol, :date, :signal, :trend, :price)
        """)
        with self.engine.begin() as conn:
            conn.execute(query, results)

    def get_active_users(self) -> list[str]:
        query = text("SELECT email FROM users WHERE is_active = 1")
        with self.engine.begin() as conn:
            rows = conn.execute(query).fetchall()
        return [row[0] for row in rows]

    def add_user(self, email: str) -> None:
        email = email.strip().lower()
        with self.engine.begin() as conn:
            conn.execute(
                text("INSERT OR IGNORE INTO users (email, is_active) VALUES (:email, 1)"),
                {"email": email}
            )
            conn.execute(
                text("UPDATE users SET is_active = 1 WHERE email = :email"),
                {"email": email}
            )

    def deactivate_user(self, email: str) -> None:
        email = email.strip().lower()
        with self.engine.begin() as conn:
            conn.execute(
                text("UPDATE users SET is_active = 0 WHERE email = :email"),
                {"email": email}
            )