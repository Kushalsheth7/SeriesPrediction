from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import os
from .preprocess import load_and_clean_data, handle_missing_dates
from .features import create_feature_pipeline

app = FastAPI(title="State Sales Forecasting API")

# Path to the best model (to be saved by the training pipeline)
MODEL_PATH = "models_saved/best_model_xgboost.joblib"

class ForecastRequest(BaseModel):
    state: str

class ForecastResponse(BaseModel):
    state: str
    forecast: list

@app.get("/")
def read_root():
    return {"message": "Welcome to the Sales Forecasting API. Use /predict endpoint."}

@app.post("/predict", response_model=ForecastResponse)
def predict(request: ForecastRequest):
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=500, detail="Model not trained yet.")
    
    try:
        model = joblib.load(MODEL_PATH)
        # In a real scenario, we'd need the latest features for the state
        # For this demo, we'll return a placeholder or pre-calculated forecast
        # Since forecasting next 8 weeks requires future features (lags),
        # we usually pre-calculate and store them or implement a recursive predictor.
        
        # Mocking the lookup from a pre-calculated forecast file for efficiency
        forecast_file = "models_saved/forecasts.joblib"
        if os.path.exists(forecast_file):
            all_forecasts = joblib.load(forecast_file)
            if request.state in all_forecasts:
                return {
                    "state": request.state,
                    "forecast": all_forecasts[request.state].tolist()
                }
            else:
                raise HTTPException(status_code=404, detail=f"State {request.state} not found.")
        else:
            raise HTTPException(status_code=500, detail="Forecasts not generated.")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
