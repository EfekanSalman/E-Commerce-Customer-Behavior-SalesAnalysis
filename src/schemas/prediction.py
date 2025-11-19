from pydantic import BaseModel, Field
from typing import Literal


class PredictionInput(BaseModel):
    # The features we used during the model training should be EXACTLY THE SAME.
    # The order doesn't matter, but the names must be correct.

    age: int = Field(..., ge=10, le=100, description="Customer Age (10-100)")
    gender: Literal["Male", "Female", "Other"] = Field(..., description="Gender")
    city: str = Field(..., min_length=2, description="City Name")
    product_category: str = Field(..., description="Category of product purchased")
    unit_price: float = Field(..., ge=0, description="Price of single unit")
    quantity: int = Field(..., ge=1, description="Number of items")
    discount_amount: float = Field(0.0, ge=0, description="Discount applied")
    total_amount: float = Field(..., ge=0, description="Total transaction amount")
    payment_method: str = Field(..., description="Credit Card, Digital Wallet, etc.")
    device_type: Literal["Mobile", "Desktop", "Tablet"] = Field(..., description="Device used")
    session_duration_minutes: float = Field(..., ge=0, description="Time spent on app")
    pages_viewed: int = Field(..., ge=0, description="Number of pages viewed")
    delivery_time_days: int = Field(..., ge=0, description="Delivery time in days")

    # We don't use it in the model, but we can keep it for logging purposes, optional.
    # order_id: Optional[str] = None

    class Config:
        # Sample data to be displayed in Swagger UI
        schema_extra = {
            "example": {
                "age": 30,
                "gender": "Male",
                "city": "Istanbul",
                "product_category": "Electronics",
                "unit_price": 1500.0,
                "quantity": 1,
                "discount_amount": 100.0,
                "total_amount": 1400.0,
                "payment_method": "Credit Card",
                "device_type": "Mobile",
                "session_duration_minutes": 15.5,
                "pages_viewed": 8,
                "delivery_time_days": 3
            }
        }


class PredictionOutput(BaseModel):
    predicted_rating: int
    model_version: str
    status: str