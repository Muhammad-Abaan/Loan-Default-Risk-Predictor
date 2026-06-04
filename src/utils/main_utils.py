import sys
import os
import pickle
import pandas as pd
import yaml

from src.exception import CustomException
from src.logger import logging
from src.constant import *

class MainUtils:
    def __init__(self):
        pass

    def read_yaml_file(self, file_path: str) -> dict:
        """
        Reads a YAML file and returns its contents as a dictionary.

        Args:
            file_path (str): The path to the YAML file.

        Returns:
            dict: The contents of the YAML file as a dictionary.
        """
        try:
            with open(file_path, 'r') as file:
                data = yaml.safe_load(file)
                logging.info(f"YAML file read successfully: {file_path}")
                return data
        except Exception as e:
            logging.error(f"Error reading YAML file: {file_path}, Error: {str(e)}")
            raise CustomException(e, sys)
        
    def read_schema_config_file(self) -> dict:
        """
        Reads the schema configuration YAML file.

        Returns:
            dict: The contents of the schema configuration file as a dictionary.
        """
        try:
            schema_config = self.read_yaml_file(os.path.join('config', 'schema.yaml'))
            logging.info("Schema configuration file read successfully.")
            return schema_config
        except Exception as e:
            logging.error(f"Error reading schema configuration file: {str(e)}")
            raise CustomException(e, sys)
        
    @staticmethod
    def save_object(file_path: str, obj: object) -> None:
        """
        Saves a Python object to a file using pickle.

        Args:
            file_path (str): The path where the object should be saved.
            obj (object): The Python object to be saved.
        """
        try:
            with open(file_path, "wb") as file_obj:
                pickle.dump(obj, file_obj)
            logging.info("Exited the save_object method of MainUtils class")
        except Exception as e:
            raise CustomException(e, sys) from e

    @staticmethod
    def load_object(file_path: str) -> object:
        """
        Loads a Python object from a file using pickle.

        Args:
            file_path (str): The path to the file from which the object should be loaded.
        Returns:
            object: The loaded Python object.
        """
        try:
            with open(file_path, "rb") as file_obj:
                obj = pickle.load(file_obj)
            logging.info("Exited the load_object method of MainUtils class")
            return obj
        except Exception as e:
            raise CustomException(e, sys) from e