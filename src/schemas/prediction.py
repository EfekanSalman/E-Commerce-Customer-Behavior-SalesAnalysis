from pydantic import BaseModel, Field, validator
from typing import Literal, Optional


# By using enum-like structures, we restrict the allowed values for categorical fields.
# This prevents inputs like "Bursa " (with trailing space) or unknown categories.
class GenderEnum(str):
    MALE = "Male"
    FEMALE = "Female"


class DeviceTypeEnum(str):
    MOBILE = "Mobile"
    DESKTOP = "Desktop"
    TABLET = "Tablet"


# Input Schema: Features required for the model to make predictions
class CustomerBehaviorInput(BaseModel):
    # We don’t use IDs inside the model, but keeping them is important for logging
    # and traceability. They are not used in training but are included in the payload.
    order_id: str = Field(..., description="Unique Order ID", example="ORD_000001-1")
    customer_id: str = Field(..., description="Customer ID", example="CUST_00001")

    # Numerical Field Validations
    age: int = Field(..., ge=10, le=100, description="Customer age (between 10–100)")
    session_duration_minutes: int = Field(..., ge=0, description="Session duration (minutes)")
    pages_viewed: int = Field(..., ge=0, description="Number of pages viewed")
    total_amount: float = Field(..., ge=0, description="Total cart amount")
    delivery_time_days: int = Field(..., ge=0, description="Delivery time (days)")

    # Categorical Fields
    gender: Literal["Male", "Female"]
    city: str = Field(..., min_length=2, description="City name")
    payment_method: str
    device_type: Literal["Mobile", "Desktop", "Tablet"]
    is_returning_customer: bool

    # Date field will come as a string; internally it will be converted to datetime if needed
    order_date: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Date in YYYY-MM-DD format"
    )

    class Config:
        # Tells Pydantic how to display example data in documentation
        schema_extra = {
            "example": {
                "order_id": "ORD_12345",
                "customer_id": "CUST_999",
                "order_date": "2023-10-25",
                "age": 35,
                "gender": "Female",
                "city": "Istanbul",
                "total_amount": 450.50,
                "device_type": "Mobile",
                "session_duration_minutes": 12,
                "pages_viewed": 5,
                "is_returning_customer": True,
                "delivery_time_days": 3,
                "payment_method": "Credit Card"
            }
        }


# Output Schema: The response returned by the API
class PredictionOutput(BaseModel):
    order_id: str
    predicted_rating: int
    prediction_probability: float  # Confidence score from the model
    risk_flag: bool  # Automatically True if predicted rating is low (1–2)
