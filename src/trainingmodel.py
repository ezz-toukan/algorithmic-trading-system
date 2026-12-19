import os
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
class TrainingModel:
    def __init__(self, model_path: str = "models/xgb_stock_model.joblib"):
        self.model_path = model_path
        self.model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="logloss"
        )
    def train(self, df_train: pd.DataFrame, feature_cols: list, test_size: float = 0.2) -> dict:
        split_idx = int(len(df_train) * (1 - test_size))

        train_df = df_train.iloc[:split_idx]
        test_df = df_train.iloc[split_idx:]

        X_train = train_df[feature_cols]
        y_train = train_df["target"]

        X_test = test_df[feature_cols]
        y_test = test_df["target"]

        self.model.fit(X_train, y_train)

        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        report = classification_report(y_test, preds, zero_division=0)

        return {
            "accuracy": acc,
            "report": report,
            "train_rows": len(X_train),
            "test_rows": len(X_test)
        }
    def predict_latest(self, latest_row: pd.DataFrame, feature_cols: list) -> dict:
        X_latest = latest_row[feature_cols]
        prediction = int(self.model.predict(X_latest)[0])
        probabilities = self.model.predict_proba(X_latest)[0]

        confidence = float(probabilities[prediction])

        return {
            "prediction": prediction,
            "direction": "UP" if prediction == 1 else "DOWN",
            "confidence": round(confidence * 100, 2)
        }
    def save_model(self) -> None:
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(self.model, self.model_path)

    def load_model(self) -> bool:
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
            return True
        return False