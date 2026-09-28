# 📉 Churn Predictor App

An end-to-end machine learning application designed to predict customer churn, featuring a trained classification model wrapped in a clean, interactive user interface.

---

## 🚀 Features
* **Real-Time Predictions:** Input customer details and get instant churn risk assessments.
* **Interactive UI:** Built with **Streamlit** for a seamless, user-friendly web interface.
* **Robust Backend:** Powered by a serialized ML model via **FastAPI** / Python backend logic.
* **Production-Ready Structure:** Clean code modularized for easy scaling and deployment.

---

## 🛠️ Tech Stack & Tools
* **Language:** Python
* **Machine Learning:** Scikit-learn, Pandas, NumPy, Joblib (Model Serialization)
* **API / Backend:** FastAPI
* **Frontend:** Streamlit
* **Containerization:** Docker

---

## 📂 Project Structure
```text
churn-predictor-app/
│
├── data/               # Dataset files
├── models/             # Serialized model (.pkl / .joblib)
├── src/                # Source code for preprocessing and prediction
├── app.py              # Streamlit frontend application
├── main.py             # FastAPI backend endpoints
├── requirements.txt    # Project dependencies
└── Dockerfile          # Container configuration
