# 🚀 End-to-End MLOps Platform: E-Commerce Rating Prediction

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-High_Performance-green?logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-Containerized-blue?logo=docker)
![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-blueviolet?logo=mlflow)
![Prometheus](https://img.shields.io/badge/Prometheus-Monitoring-orange?logo=prometheus)
![CI/CD](https://img.shields.io/badge/GitHub_Actions-Automated-black?logo=github)

## 📖 Overview

This project is a production-grade **Machine Learning Operations (MLOps) system** designed to predict customer satisfaction based on e-commerce behavior.

It demonstrates a complete **end‑to‑end ML lifecycle**, including:

* **Experiment Tracking** with MLflow.
* **Hyperparameter Optimization** with Optuna.
* **Real-time Serving** using FastAPI.
* **Monitoring** with Prometheus.
* **Container Orchestration** via Docker Compose.
* **Automated Testing & CI/CD** through GitHub Actions.

---

## 🏗️ Architecture & Features

### **1. Data & Model Pipeline 🧠**

* **Robust Preprocessing:** Scikit-Learn Pipelines prevent training/serving skew.
* **Data Contracts:** Pydantic schemas enforce strict input validation.
* **Imbalance Handling:** Automatic `sample_weight` generation for minority classes.
* **Auto Tuning:** Optuna Bayesian optimization for XGBoost.

### **2. MLOps Infrastructure ⚙️**

* **MLflow Model Registry:** Tracks experiments, metrics, parameters, and artifacts.
* **Prometheus Monitoring:** `/metrics` endpoint exposes real-time system metrics.
* **Reproducibility:** Dockerized environment ensures consistent behavior across all systems.

---

## 🛠️ Tech Stack

| Component         | Tool             | Description                    |
| :---------------- | :--------------- | :----------------------------- |
| **Language**      | Python 3.9+      | Core logic                     |
| **API Framework** | FastAPI          | High-performance async API     |
| **ML Core**       | XGBoost, Sklearn | Training + Preprocessing       |
| **Optimization**  | Optuna           | Hyperparameter tuning          |
| **Tracking**      | MLflow           | Experiment tracking & registry |
| **Monitoring**    | Prometheus       | Metrics and observability      |
| **Container**     | Docker & Compose | Deployment & orchestration     |
| **CI/CD**         | GitHub Actions   | Automated tests & integration  |

---

## 🚀 Getting Started

### **Prerequisites**

* Docker & Docker Compose installed

---

### **1. Build and Run the Entire System**

```bash
docker-compose up --build
```

### **2. Access Points**

| Service               | URL                                                            |
| :-------------------- | :------------------------------------------------------------- |
| 🔮 API (Swagger UI)   | [http://localhost:8000/docs](http://localhost:8000/docs)       |
| 📊 MLflow Dashboard   | [http://localhost:5000](http://localhost:5000)                 |
| 📈 Prometheus Metrics | [http://localhost:8000/metrics](http://localhost:8000/metrics) |

---

## 🧪 Training the Model

Run training **inside the Docker network** so it can reach the MLflow server.

### Ensure containers are running

```bash
docker-compose up -d
```

### Trigger training

```bash
docker-compose exec api python src/ml/train_model.py
```

### View results

Open: [http://localhost:5000](http://localhost:5000)

You will see:

* A new experiment run
* Logged metrics (Accuracy, F1)
* Saved model artifacts

---

## 📂 Project Structure

```
.
├── .github/workflows/         # CI/CD pipelines
├── data/raw/                  # Dataset
├── mlruns/                    # MLflow storage
├── models/                    # Local .joblib backups
├── src/
│   ├── api/
│   │   └── main.py            # API with Prometheus metrics
│   ├── ml/
│   │   ├── train_model.py     # MLflow-integrated training
│   │   └── tune_model.py      # Optuna optimization
│   ├── schemas/               # Pydantic schemas
│   └── services/              # Business logic modules
├── Dockerfile                 # API container
├── docker-compose.yml         # Orchestration (API + MLflow)
├── stress_test.py             # Load testing
└── requirements.txt           # Dependencies
```

---

## 📡 API Usage Example

### **Endpoint:** `POST /predict`

#### Request

```json
{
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
```

#### Response

```json
{
  "predicted_rating": 4,
  "model_version": "v1_xgboost",
  "status": "success"
}
```

---

## ✅ Status

Fully containerized **end‑to‑end MLOps platform** with experiment tracking, reproducible training, real-time inference, and monitoring.
