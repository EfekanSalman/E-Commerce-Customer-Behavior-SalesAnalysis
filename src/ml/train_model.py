import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

# --- 1. CONFIGURATION & CONSTANTS ---
CURRENT_SCRIPT_PATH = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(CURRENT_SCRIPT_PATH)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "ecommerce_customer_behavior_dataset_v2.csv")
MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "models", "customer_rating_model.joblib")

TARGET_COLUMN = "Customer_Rating"
DROP_COLS = ["Order_ID", "Customer_ID", "Date"]


def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Dataset not found at: {path}")

    print(f"📂 Loading dataset: {path}")
    df = pd.read_csv(path)
    return df


def get_pipeline():
    """
    Constructs the preprocessing pipeline.
    """
    # Numeric Features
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
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    # XGBoost Classifier with OPTIMIZED PARAMETERS (From Optuna)
    clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(
            n_estimators=120,  # Optimized
            max_depth=10,  # Optimized
            learning_rate=0.093,  # Optimized
            subsample=0.61,  # Optimized
            colsample_bytree=0.60,  # Optimized
            gamma=0.06,  # Optimized
            objective='multi:softmax',
            num_class=6,
            eval_metric='mlogloss',
            random_state=42,
            n_jobs=-1
        ))
    ])

    return clf


def train():
    # 1. Directory Setup
    model_dir = os.path.dirname(MODEL_SAVE_PATH)
    os.makedirs(model_dir, exist_ok=True)

    # 2. Load Data
    df = load_data(DATA_PATH)

    # 3. Prepare X and y
    X = df.drop(columns=[TARGET_COLUMN] + DROP_COLS, errors='ignore')
    y = df[TARGET_COLUMN] - 1

    # 4. Split
    print("✂️  Splitting dataset into Train/Test...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 5. Calculate Weights (Crucial Step)
    print("⚖️  Calculating sample weights...")
    sample_weights = compute_sample_weight('balanced', y=y_train)

    # 6. Train
    print("⚙️  Training Final Model with Optimized Parameters...")
    pipeline = get_pipeline()
    pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)

    # 7. Evaluate
    print("📊 Final Evaluation...")
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"\n🏆 Accuracy: {acc:.4f}")
    print(f"🏆 Weighted F1 Score: {f1:.4f}")
    print("\n📝 Classification Report:")
    print(classification_report(y_test, y_pred))

    # 8. Save
    print(f"💾 Saving production model to: {MODEL_SAVE_PATH}")
    joblib.dump(pipeline, MODEL_SAVE_PATH)
    print("✅ FINAL MODEL SAVED. Ready for API Deployment.")


if __name__ == "__main__":
    train()