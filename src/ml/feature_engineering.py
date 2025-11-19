import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# 1. Custom Transformer: Date Processing
# Converts date data into numerical components that the model can understand.
class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, date_col="Date"):
        self.date_col = date_col

    def fit(self, X, y=None):
        return self  # Nothing to learn here

    def transform(self, X):
        X_copy = X.copy()
        # Convert to pandas datetime
        X_copy[self.date_col] = pd.to_datetime(X_copy[self.date_col])

        # Extract new features
        X_copy['month'] = X_copy[self.date_col].dt.month
        X_copy['day_of_week'] = X_copy[self.date_col].dt.dayofweek
        X_copy['is_weekend'] = (X_copy['day_of_week'] >= 5).astype(int)

        # Drop the original date column and unused ID columns
        cols_to_drop = [self.date_col, 'Order_ID', 'Customer_ID']
        # Drop only if they exist to avoid errors
        X_copy = X_copy.drop(columns=[c for c in cols_to_drop if c in X_copy.columns])
        return X_copy


# 2. Pipeline Creation Function
def create_preprocessing_pipeline():
    """
    Returns a pipeline that prepares raw data for the model.
    """

    # Numerical Features: Impute missing values + Scale
    numeric_features = [
        'Age', 'Unit_Price', 'Quantity', 'Discount_Amount',
        'Total_Amount', 'Session_Duration_Minutes',
        'Pages_Viewed', 'Delivery_Time_Days'
    ]
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),  # Fill missing values with median
        ('scaler', StandardScaler())  # Standardize data (mean=0, std=1)
    ])

    # Categorical Features: Impute missing values + One-Hot Encode
    categorical_features = ['Gender', 'City', 'Product_Category', 'Payment_Method', 'Device_Type']
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        # handle_unknown='ignore': Avoid errors if unseen category appears during inference
    ])

    # Boolean Variables: True/False -> 1/0
    # (OneHotEncoder would handle some of these, but being explicit is better)

    # Combine numeric and categorical transformations
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'  # Pass through any remaining columns (e.g., derived month)
    )

    # Main Pipeline: First extract date features -> then apply preprocessing
    full_pipeline = Pipeline(steps=[
        ('date_extractor', DateFeatureExtractor(date_col='Date')),
        ('preprocessor', preprocessor)
    ])

    return full_pipeline
