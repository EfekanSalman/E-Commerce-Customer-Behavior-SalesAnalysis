import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

# --- 1. CONFIGURATION AND CONSTANTS ---
# File paths are dynamic so it works both locally and in Docker.
CURRENT_SCRIPT_PATH = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(CURRENT_SCRIPT_PATH)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "ecommerce_customer_behavior_dataset_v2.csv")
MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "models", "customer_rating_model.joblib")

TARGET_COLUMN = "Customer_Rating"
DROP_COLS = ["Order_ID", "Customer_ID", "Date"]


def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Dataset not found: {path}")

    print(f"📂 Loading data: {path}")
    df = pd.read_csv(path)
    return df


def get_pipeline():
    """
    Creates the Pipeline that includes data preprocessing and the Model.
    Parameters were determined through Optuna optimization.
    """
    # Numerical Features
    numeric_features = [
        'Age', 'Unit_Price', 'Quantity', 'Discount_Amount',
        'Total_Amount', 'Session_Duration_Minutes',
        'Pages_Viewed', 'Delivery_Time_Days'
    ]
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical Features
    categorical_features = ['Gender', 'City', 'Product_Category', 'Payment_Method', 'Device_Type']
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        # Production Safety: If an unseen category appears, ignore instead of raising an error
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    # XGBoost Classifier - OPTIMIZED PARAMETERS
    clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(
            n_estimators=120,  # From Optuna
            max_depth=10,  # From Optuna
            learning_rate=0.093,  # From Optuna
            subsample=0.61,  # From Optuna
            colsample_bytree=0.60,  # From Optuna
            gamma=0.06,  # From Optuna
            objective='multi:softmax',
            num_class=6,
            eval_metric='mlogloss',
            random_state=42,
            n_jobs=-1
        ))
    ])

    return clf


def train():
    # 1. Prepare model directory
    model_dir = os.path.dirname(MODEL_SAVE_PATH)
    os.makedirs(model_dir, exist_ok=True)

    # 2. MLflow configuration
    # If running inside Docker → "http://mlflow:5000"
    # If local → "http://localhost:5000"
    # Environment variable will come from Docker Compose.
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(mlflow_uri)

    # Set the experiment name (visible in MLflow UI)
    mlflow.set_experiment("Ecommerce_Rating_Prediction")

    # 3. Load and prepare data
    df = load_data(DATA_PATH)

    # XGBoost expects classes to start from 0 (Dataset is 1–5, we convert to 0–4)
    X = df.drop(columns=[TARGET_COLUMN] + DROP_COLS, errors='ignore')
    y = df[TARGET_COLUMN] - 1

    print("✂️  Splitting data into Train/Test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Compute sample weights for class imbalance
    print("⚖️  Calculating sample weights...")
    sample_weights = compute_sample_weight('balanced', y=y_train)

    # 5. Training and MLflow Logging
    print("🚀 Starting MLflow Run...")
    with mlflow.start_run():
        print("⚙️  Training model...")
        pipeline = get_pipeline()

        # Train model with sample weights
        pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)

        # Evaluation
        print("📊 Evaluating model...")
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')

        print(f"\n🏆 Accuracy: {acc:.4f}")
        print(f"🏆 Weighted F1 Score: {f1:.4f}")

        # --- MLFLOW LOGGING ---
        # 1. Log metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # 2. Log parameters
        mlflow.log_param("model_type", "XGBoost")
        mlflow.log_param("optimized_by", "Optuna")

        # 3. Log model as an MLflow Artifact
        mlflow.sklearn.log_model(pipeline, "model")
        print("✅ Model saved to MLflow.")

        # --- LOCAL SAVE ---
        # Save for prediction API (prediction_service.py)
        print(f"💾 Saving production model: {MODEL_SAVE_PATH}")
        joblib.dump(pipeline, MODEL_SAVE_PATH)
        print("✅ Process Completed.")


if __name__ == "__main__":
    try:
        train()
    except Exception as e:
        print(f"❌ Critical Error: {e}")
        # Warn if MLflow connection fails
        print("💡 TIP: Is the MLflow server running? (docker-compose up)")
