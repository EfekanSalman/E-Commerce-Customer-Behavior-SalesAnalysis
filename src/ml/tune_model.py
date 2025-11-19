import optuna
import pandas as pd
import numpy as np
import xgboost as xgb
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

# --- 1. CONFIGURATION ---
CURRENT_SCRIPT_PATH = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(CURRENT_SCRIPT_PATH)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "ecommerce_customer_behavior_dataset_v2.csv")
TARGET_COLUMN = "Customer_Rating"
DROP_COLS = ["Order_ID", "Customer_ID", "Date"]


def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Dataset not found at: {path}")
    return pd.read_csv(path)


def get_preprocessor():
    """
    Returns only the preprocessing part of the pipeline.
    We need this separate to recreate it inside the optimization loop.
    """
    numeric_features = [
        'Age', 'Unit_Price', 'Quantity', 'Discount_Amount',
        'Total_Amount', 'Session_Duration_Minutes',
        'Pages_Viewed', 'Delivery_Time_Days'
    ]
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_features = ['Gender', 'City', 'Product_Category', 'Payment_Method', 'Device_Type']
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    return preprocessor


def objective(trial):
    """
    The objective function for Optuna.
    Optuna tries different parameters here to maximize the return value (F1 Score).
    """
    # 1. Load Data
    df = load_data(DATA_PATH)

    # 2. Prepare X and y
    X = df.drop(columns=[TARGET_COLUMN] + DROP_COLS, errors='ignore')
    y = df[TARGET_COLUMN] - 1  # XGBoost expects 0-based classes

    # 3. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 4. Define Search Space (The range of parameters Optuna can pick from)
    param = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),  # Number of trees
        'max_depth': trial.suggest_int('max_depth', 3, 10),  # Depth of each tree
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),  # Speed of learning
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),  # Fraction of samples used per tree
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),  # Fraction of features used
        'gamma': trial.suggest_float('gamma', 0, 5),  # Minimum loss reduction for split
        'objective': 'multi:softmax',
        'num_class': 6,
        'random_state': 42,
        'n_jobs': -1  # Use all CPU cores
    }

    # 5. Calculate Weights (Crucial for Imbalanced Data)
    sample_weights = compute_sample_weight('balanced', y=y_train)

    # 6. Build Pipeline with dynamic parameters
    pipeline = Pipeline(steps=[
        ('preprocessor', get_preprocessor()),
        ('classifier', xgb.XGBClassifier(**param))
    ])

    # 7. Train
    pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)

    # 8. Evaluate
    y_pred = pipeline.predict(X_test)

    # We optimize for Weighted F1 Score because classes are imbalanced.
    # Accuracy can be misleading.
    f1 = f1_score(y_test, y_pred, average='weighted')

    return f1


def main():
    print("🧠 Starting Hyperparameter Optimization with Optuna...")
    print("⏳ This might take a few minutes depending on your CPU...")

    # Create a study object and specify the direction is 'maximize'.
    study = optuna.create_study(direction='maximize')

    # Run 20 trials (experiments)
    study.optimize(objective, n_trials=20)

    print("\n🎉 Optimization Finished!")
    print(f"🏆 Best Trial F1 Score: {study.best_trial.value:.4f}")
    print("⚙️  Best Parameters:")
    for key, value in study.best_trial.params.items():
        print(f"    {key}: {value}")

    # Optional: Save the best parameters to a file for later use
    # (Or you can manually update train_model.py with these values)


if __name__ == "__main__":
    main()