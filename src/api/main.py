from fastapi import FastAPI, HTTPException
from src.schemas.prediction import PredictionInput, PredictionOutput
from src.services.prediction_service import PredictionService
from prometheus_fastapi_instrumentator import Instrumentator

# Start the application
app = FastAPI(
    title="E-Commerce Customer Behavior API",
    description="Predicts customer satisfaction rating based on shopping behavior.",
    version="1.0.0"
)

# Start the service (Global instance)
prediction_service = PredictionService()

# Start the Monitoring
Instrumentator().instrument(app).expose(app)


@app.on_event("startup")
async def startup_event():
    """App başlarken modeli belleğe yükle."""
    try:
        prediction_service.load_model()
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        # Modeli yükleyemezsek app çalışmasın daha iyi
        raise e


@app.get("/")
def root():
    return {"message": "Customer Rating Prediction API is Running! 🚀"}


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": prediction_service.model is not None}


@app.post("/predict", response_model=PredictionOutput)
def predict_rating(input_data: PredictionInput):
    try:
        # Hand over the job to the service
        rating = prediction_service.predict(input_data)

        return {
            "predicted_rating": rating,
            "model_version": "v1_xgboost",
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))