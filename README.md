# Stock Market Prediction System

نظام متكامل لتوقع اتجاه حركة الأسهم يومياً باستخدام **XGBoost** و **SQLite**، مع لوحة تحكم ويب مبنية بـ **Flask** لعرض الإشارات والأسعار ونسبة الثقة.

## Project Structure

```text
first-real-project/
├── data/
│   └── trading_system.db
├── models/
│   └── xgb_stock_model.joblib
├── src/
│   ├── config.py
│   ├── database_class.py
│   ├── marketdata.py
│   ├── FeatureEngineer.py
│   ├── trainingmodel.py
│   └── notifier.py
├── templates/
│   └── index.html
├── app.py
├── main.py
└── train.py
```

## Architecture & Data Flow

```mermaid
flowchart TD
    YF[Yahoo Finance] --> MD[src/marketdata.py]
    CFG[src/config.py] --> MD
    CFG --> MAIN[main.py]
    CFG --> APP[app.py]

    MD --> DBCLASS[src/database_class.py]
    DBCLASS <--> DB[(data/trading_system.db)]

    DB --> FE[src/FeatureEngineer.py]
    FE --> TRAIN[train.py]
    TRAIN --> TM[src/trainingmodel.py]
    TM --> MODEL[(models/xgb_stock_model.joblib)]

    MODEL --> MAIN
    FE --> MAIN
    MAIN --> DBCLASS
    MAIN --> NOTIF[src/notifier.py]

    DB --> APP
    MODEL --> APP
    FE --> APP
    APP --> UI[templates/index.html]
```

## How to Run

1. **تدريب النموذج:**
   ```bash
   python train.py
   ```
2. **تشغيل دورة التوقعات الكاملة:**
   ```bash
   python main.py
   ```
3. **تشغيل واجهة الويب (Dashboard):**
   ```bash
   python app.py
   ```
   ثم افتح الرابط: `http://127.0.0.1:5000`