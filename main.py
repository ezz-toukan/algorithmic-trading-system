import os
from dotenv import load_dotenv

from src.config import DEFAULT_TICKERS
from src.database_class import Database
from src.marketdata import MarketData
from src.FeatureEngineer import FeatureEngineer
from src.trainingmodel import TrainingModel
from src.note import EmailNotifier
MODEL_PATH = "models/xgb_stock_model.joblib"
DRY_RUN = True
def main():
    load_dotenv("src/.env")

    db = Database()
    market_data = MarketData(db)
    trainer = TrainingModel(model_path=MODEL_PATH)

    if not trainer.load_model():
        print("Model not found. Please train and save the model first.")
        return

    feature_cols = list(trainer.model.feature_names_in_)

    results = []
    lines = []

    for ticker in DEFAULT_TICKERS:
        try:
            market_data.update_ticker_data(ticker)
            df = db.load_market_data(ticker)

            engineer = FeatureEngineer(df)
            df_features = engineer.build_features(df)

            latest_row = df_features.iloc[[-1]]
            pred = trainer.predict_latest(latest_row, feature_cols)

            signal = "BUY" if pred["prediction"] == 1 else "SELL"
            trend = "UP" if pred["direction"] == "UP" else "DOWN"
            latest_date = str(df.index[-1].date())
            latest_price = float(df["close"].iloc[-1])

            results.append({
                "symbol": ticker,
                "date": latest_date,
                "signal": signal,
                "trend": trend,
                "price": latest_price,
            })

            lines.append(
                f"{ticker}: {signal} ({trend} | Confidence {pred['confidence']}%) | "
                f"Price {latest_price:.2f} | {latest_date}"
            )
        except Exception as e:
            lines.append(f"{ticker}: Error occurred ({e})")

    if results:
        db.save_signals(results)

    body = "\n".join(lines)

    if DRY_RUN:
        print(body)
        return

    users = db.get_active_users()
    if not users:
        print(" No registered users found  ")
        return

    notifier = EmailNotifier(
        os.getenv("SENDER_EMAIL"),
        os.getenv("EMAIL_APP_PASSWORD"),
    )

    for user_email in users:
        sent = notifier.send_message(user_email, "Daily Market Report", body)
        print(f"{user_email}: {'Sent' if sent else 'Failed to send'}")
        


if __name__ == "__main__":
    main()
    