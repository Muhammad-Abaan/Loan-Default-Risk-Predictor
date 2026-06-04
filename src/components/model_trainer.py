import os
import sys
from dataclasses import dataclass

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging
from src.utils.main_utils import MainUtils

@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()
        self.utils = MainUtils()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Split training and test input data")
            
            # Since we concatenated the target as the last column
            X_train_full = train_array[:, :-1]
            y_train_full = train_array[:, -1]
            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            # We need to perform Train-Validation Split here
            # because SMOTE should only be applied to the TRAINING part of the split, 
            # not the validation part.
            logging.info("Performing Train-Test Split (stratified) to apply SMOTE correctly")
            X_train, X_valid, y_train, y_valid = train_test_split(
                X_train_full, y_train_full, test_size=0.25, random_state=42, stratify=y_train_full
            )

            logging.info(f"Before SMOTE: {X_train.shape}, {y_train.shape}")
            
            # Apply SMOTE to Training Data Only
            smote = SMOTE(random_state=42)
            X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
            
            logging.info(f"After SMOTE: {X_train_res.shape}, {y_train_res.shape}")

            # Load hyperparameters from config/model.yaml
            model_config = self.utils.read_yaml_file(os.path.join('config', 'model.yaml'))
            xgb_params = model_config.get('xgboost', {})

            model = XGBClassifier(**xgb_params)

            logging.info(f"Training XGBoost Model...")
            model.fit(X_train_res, y_train_res)

            logging.info("Model training complete")

            # Evaluation on Validation Set
            y_pred = model.predict(X_valid)
            y_proba = model.predict_proba(X_valid)[:, 1]

            accuracy = accuracy_score(y_valid, y_pred)
            roc_auc = roc_auc_score(y_valid, y_proba)
            
            logging.info(f"Validation Accuracy: {accuracy}")
            logging.info(f"Validation ROC-AUC: {roc_auc}")
            logging.info(f"Classification Report:\n{classification_report(y_valid, y_pred)}")

            # Saving the model
            save_path = self.model_trainer_config.trained_model_file_path
            self.utils.save_object(
                file_path=save_path,
                obj=model
            )

            logging.info(f"Model saved at {save_path}")

            return accuracy

        except Exception as e:
            raise CustomException(e, sys)