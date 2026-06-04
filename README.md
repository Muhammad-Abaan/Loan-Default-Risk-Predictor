# Loan Default Risk Predictor

This project aims to predict the risk of a client defaulting on a loan using a machine learning model built on top of XGBoost. It takes various client attributes ranging from external scoring sources to personal and employment information to estimate the likelihood of default, helping financial institutions make data driven lending decisions.

## Features
- **Data Ingestion:** Automated loading of raw datasets.
- **Data Transformation:** Comprehensive pipeline handling missing values, standardizing numerical features, and encoding categorical variables.
- **Handling Class Imbalance:** Uses SMOTE during the training phase to address imbalanced datasets properly without introducing data leakage.
- **Model Training:** Utilizes `XGBClassifier` tuned for robust performance, optimized for the ROC-AUC metric.
- **Prediction Pipeline:** End-to-end inference pipeline supporting dynamic input data.
- **Web Interface:** A clean, minimal frontend built with Flask and Bootstrap for interacting with the model in real-time.

## Project Structure
```text
├── artifacts/              # Contains the serialized preprocessor and trained model (.pkl)
├── config/                 # Configuration files (e.g., model.yaml)
├── data/                   # Raw and processed datasets
├── logs/                   # Application logs
├── notebooks/              # Jupyter notebooks for EDA, preprocessing, and model training
├── src/
│   ├── components/         # Core ML modules (data ingestion, transformation, trainer)
│   ├── pipeline/           # Training and prediction pipelines
│   ├── utils/              # Helper functions and utilities
│   ├── exception.py        # Custom exception handling
│   └── logger.py           # Custom logging configuration
├── static/                 # Static assets for the web app (CSS, JS, images)
├── templates/              # HTML templates (index.html)
├── app.py                  # Flask web application entry point
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository_url>
   cd "Loan Default Risk Predictor Final"
   ```

2. **Create a virtual environment (optional but recommended)**
   ```bash
   python -m venv myenv
   myenv\Scripts\activate  # On Windows
   # source myenv/bin/activate  # On Unix/macOS
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the Model (If not using pre-trained artifacts)**
   ```bash
   python -m src.pipeline.train_pipeline
   ```

5. **Run the Application**
   ```bash
   python app.py
   ```
   The application will be available at `http://127.0.0.1:5000/`.

## Technologies Used
- **Python 3.x**
- **Machine Learning:** Scikit-Learn, XGBoost, Imbalanced-Learn (SMOTE), Category-Encoders
- **Data Manipulation:** Pandas, NumPy
- **Web Framework:** Flask
- **Frontend:** HTML5, CSS3, Bootstrap 5

## Notes
- Ensure `application_train.csv` and `application_test.csv` are placed in the `artifacts/` or `data/` directory before running the training pipeline for the first time.
- The web interface primarily highlights the top 10 most predictive features identified during model evaluation for streamlined risk analysis.
