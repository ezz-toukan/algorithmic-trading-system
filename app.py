import sqlite3
from flask import Flask, render_template, redirect, url_for

from src.config import DB_PATH, DEFAULT_TICKERS
from src.database_class import Database
from src.marketdata import MarketData
from src.FeatureEngineer import FeatureEngineer
from src.trainingmodel import TrainingModel

MODEL_PATH = "models/xgb_stock_model.joblib"

app = Flask(__name__)


def ensure_confidence_column():
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("ALTER TABLE signals_log ADD COLUMN confidence REAL")
        conn.commit()
    except sqlite3.OperationalError:
        pass
    finally:
        conn.close()


def get_latest_signals():
    ensure_confidence_column()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute(
        """
        SELECT symbol, date, signal, trend, price, confidence
        FROM signals_log
        WHERE rowid IN (
            SELECT MAX(rowid)
            FROM signals_log
            GROUP BY symbol
        )
        ORDER BY symbol
        """
    )
    rows = [dict(row) for row in cur.fetchall()]
    conn.close()
    return rows


def run_predictions():
    db = Database()
    market_data = MarketData(db)
    trainer = TrainingModel(model_path=MODEL_PATH)

    if not trainer.load_model():
        return

    feature_cols = list(trainer.model.feature_names_in_)
    results = []

    for ticker in DEFAULT_TICKERS:
        try:
            market_data.update_ticker_data(ticker)
            df = db.load_market_data(ticker)

            engineer = FeatureEngineer(df)
            df_features = engineer.build_features(df)

            latest_row = df_features.iloc[[-1]]
            pred = trainer.predict_latest(latest_row, feature_cols)

            signal = "شراء" if pred["prediction"] == 1 else "بيع"
            trend = "صاعد" if pred["direction"] == "UP" else "نازل"
            latest_date = str(df.index[-1].date())
            latest_price = float(df["close"].iloc[-1])

            results.append({
                "symbol": ticker,
                "date": latest_date,
                "signal": signal,
                "trend": trend,
                "price": latest_price,
                "confidence": pred["confidence"],
            })
        except Exception:
            continue

    if results:
        ensure_confidence_column()
        db.save_signals(results)
        conn = sqlite3.connect(DB_PATH)
        for item in results:
            conn.execute(
                """
                UPDATE signals_log
                SET confidence = ?
                WHERE rowid = (
                    SELECT MAX(rowid) FROM signals_log WHERE symbol = ?
                )
                """,
                (item["confidence"], item["symbol"]),
            )
        conn.commit()
        conn.close()


@app.route("/")
def index():
    signals = get_latest_signals()
    return render_template("index.html", signals=signals)


@app.route("/update", methods=["POST"])
def update():
    run_predictions()
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)