import logging 
import os
from datetime import datetime

LOG_FILE = f"{datetime.now().strftime("%d-%m-%Y_%H-%M-%S")}.log"

logs_dir_path = os.path.join(os.getcwd(), "logs")
os.makedirs(logs_dir_path, exist_ok=True)

LOG_FILE_path = os.path.join(logs_dir_path, LOG_FILE)

logging.basicConfig(
    filename=LOG_FILE_path,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)