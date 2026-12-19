import pandas as pd

from src.config import DEFAULT_TICKERS
from src.database_class import Database
from src.marketdata import MarketData
from src.FeatureEngineer import FeatureEngineer
from src.trainingmodel import TrainingModel

MODEL_PATH = "models/xgb_stock_model.joblib"


def main():
    db = Database()
    market_data = MarketData(db)
    trainer = TrainingModel(model_path=MODEL_PATH)

    all_dfs = []
    for ticker in DEFAULT_TICKERS:
        market_data.update_ticker_data(ticker, period="2y")
        df = db.load_market_data(ticker)
        if df.empty:
            continue
        engineer = FeatureEngineer(df)
        df_features = engineer.build_features(df)
        all_dfs.append(df_features)

    if not all_dfs:
        print("ما في بيانات كافية للتدريب.")
        return

    full_df = pd.concat(all_dfs, ignore_index=True)
    excluded = {"Date", "date", "ticker", "open", "high", "low", "close", "volume", "target"}
    feature_cols = [col for col in full_df.columns if col not in excluded]

    metrics = trainer.train(full_df, feature_cols)
    trainer.save_model()

    print(f"Train rows: {metrics['train_rows']} | Test rows: {metrics['test_rows']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(metrics["report"])
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()