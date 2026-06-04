import os
import sys
import pandas as pd
from src.constant import APPLICATION_TEST_PATH, APPLICATION_TRAIN_PATH
from dataclasses import dataclass
from src.logger import logging
from src.exception import CustomException

@dataclass
class DataIngestionConfig: 
    train_data_path: str = APPLICATION_TRAIN_PATH
    test_data_path: str = APPLICATION_TEST_PATH
    train_file_name: str = "application_train.csv"
    test_file_name: str = "application_test.csv"
    artifact_folder: str = "artifacts"


class DataIngestion:
    def __init__(self):
        self.config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Data Ingestion Started")
        try:
            os.makedirs(self.config.artifact_folder, exist_ok=True)
            logging.info(f"Artifact folder created at: {self.config.artifact_folder}")

            dst_path = os.path.join(self.config.artifact_folder, self.config.train_file_name)
            df = pd.read_csv(self.config.train_data_path)
            df.to_csv(dst_path, index=False)
            logging.info(f"Training data ingested at: {dst_path}")

            dst_path = os.path.join(self.config.artifact_folder, self.config.test_file_name)
            df = pd.read_csv(self.config.test_data_path)
            df.to_csv(dst_path, index=False)
            logging.info(f"Test data ingested at: {dst_path}")

            logging.info("Data Ingestion Completed")
            
            return (
                os.path.join(self.config.artifact_folder, self.config.train_file_name),
                os.path.join(self.config.artifact_folder, self.config.test_file_name)
            )

        except Exception as e:
            logging.error(f'Error Occured During Data Ingestion: {str(e)}')
            raise CustomException(e, sys)

