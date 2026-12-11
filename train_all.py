from src.database.db_manager import init_db
from src.models.lstm_rainfall import train_lstm_model
from src.models.flood_predictor import train_flood_models

if __name__ == "__main__":
    print("1/3 Initializing MySQL tables...")
    init_db()

    print("2/3 Training LSTM 0-3 hr rainfall model on Open-Meteo Bengaluru archive...")
    lstm_metrics = train_lstm_model(days_back=120, epochs=15)
    print("LSTM Metrics:", lstm_metrics)

    print("3/3 Training XGBoost (depth) & Random Forest (risk) flood models...")
    flood_metrics = train_flood_models()
    print("Flood Model Metrics:", flood_metrics)
    print("Training complete! Models saved in saved_models/.")
