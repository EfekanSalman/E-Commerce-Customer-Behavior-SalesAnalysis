import joblib
import os
import pandas as pd
from src.schemas.prediction import PredictionInput


class PredictionService:
    def __init__(self):
        self.model = None
        self.model_path = self._get_model_path()

    def _get_model_path(self):
        # Dynamic pathfinding (as in the Train script)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        return os.path.join(project_root, "models", "customer_rating_model.joblib")

    def load_model(self):
        """Loads the model from disk if not already loaded."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}. Did you run train_model.py?")

        print(f"🧠 Loading model from: {self.model_path}")
        self.model = joblib.load(self.model_path)
        print("✅ Model loaded successfully.")

    def predict(self, input_data: PredictionInput) -> int:
        """
        Makes a prediction based on input data.
        """
        if not self.model:
            self.load_model()

        # 1. Convert the Pydantic model to a DataFrame
        # Our model expects a DataFrame (ColumnTransformer looks at column names)
        input_df = pd.DataFrame([input_data.dict()])

        # 2. Correct the column names (API uses snake_case, Model uses Title Case)
        # API: unit_price -> Model: Unit_Price
        # This mapping is critical!
        column_mapping = {
            "age": "Age",
            "gender": "Gender",
            "city": "City",
            "product_category": "Product_Category",
            "unit_price": "Unit_Price",
            "quantity": "Quantity",
            "discount_amount": "Discount_Amount",
            "total_amount": "Total_Amount",
            "payment_method": "Payment_Method",
            "device_type": "Device_Type",
            "session_duration_minutes": "Session_Duration_Minutes",
            "pages_viewed": "Pages_Viewed",
            "delivery_time_days": "Delivery_Time_Days"
        }
        input_df = input_df.rename(columns=column_mapping)

        # 3. Make a prediction
        prediction = self.model.predict(input_df)[0]

        # 4. Convert Result
        # We are adding +1 again to show the user (between 1 and 5).
        return int(prediction) + 1