#هذا رح اجيب فيه داتا تبع اليوم واحطها جوا الموديل عشان يطلع التوقع 
import joblib
import pandas as pd


class Predictor:
    def __init__(self, model_path: str):
        self.model = joblib.load(model_path)
        self.feature_columns = list(self.model.feature_names_in_)
    def predict_latest(self, ticker: str, df_features: pd.DataFrame) -> dict:
        if df_features.empty:
            raise ValueError(f"لا توجد بيانات كافية للسهم {ticker}")

        latest_row = df_features.iloc[[-1]]
        X_latest = latest_row[self.feature_columns]

        pred = self.model.predict(X_latest)[0]

        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X_latest)[0]
            confidence = float(max(proba) * 100)
        else:
            confidence = 0.0

        signal = "شراء" if pred == 1 else "بيع"
        latest_date = str(pd.to_datetime(latest_row.index[-1]).date())
        latest_price = float(latest_row["close"].iloc[-1])

        return {
            "symbol": ticker,
            "date": latest_date,
            "signal": signal,
            "trend": "صاعد" if pred == 1 else "نازل",
            "price": latest_price,
            "confidence": round(confidence, 2),
        }