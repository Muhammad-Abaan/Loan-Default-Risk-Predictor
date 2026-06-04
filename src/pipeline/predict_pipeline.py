import sys
import os
import pandas as pd
from src.exception import CustomException
from src.utils.main_utils import MainUtils

class PredictPipeline:
    def __init__(self):
        self.utils = MainUtils()
        self.artifact_dir = "artifacts"

    def predict(self, features):
        try:
            model_path = os.path.join(self.artifact_dir, "model.pkl")
            preprocessor_path = os.path.join(self.artifact_dir, "preprocessor.pkl")
            
            print("Loading model and preprocessor...")
            model = self.utils.load_object(file_path=model_path)
            preprocessor = self.utils.load_object(file_path=preprocessor_path)
            
            print("Transforming features...")
            data_scaled = preprocessor.transform(features)
            
            print("Predicting...")
            preds = model.predict(data_scaled)
            probs = model.predict_proba(data_scaled)[:, 1]
            
            return preds, probs
        
        except Exception as e:
            raise CustomException(e, sys)


class CustomData:
    def __init__(self,
                 EXT_SOURCE_2: float,
                 EXT_SOURCE_3: float,
                 NAME_EDUCATION_TYPE: str,
                 NAME_INCOME_TYPE: str,
                 OCCUPATION_TYPE: str,
                 FLAG_OWN_CAR: str,
                 CODE_GENDER: str,
                 FLAG_DOCUMENT_3: int,
                 DAYS_EMPLOYED: float,
                 ORGANIZATION_TYPE: str):
        
        self.EXT_SOURCE_2 = EXT_SOURCE_2
        self.EXT_SOURCE_3 = EXT_SOURCE_3
        self.NAME_EDUCATION_TYPE = NAME_EDUCATION_TYPE
        self.NAME_INCOME_TYPE = NAME_INCOME_TYPE
        self.OCCUPATION_TYPE = OCCUPATION_TYPE
        self.FLAG_OWN_CAR = FLAG_OWN_CAR
        self.CODE_GENDER = CODE_GENDER
        self.FLAG_DOCUMENT_3 = FLAG_DOCUMENT_3
        self.DAYS_EMPLOYED = DAYS_EMPLOYED
        self.ORGANIZATION_TYPE = ORGANIZATION_TYPE

    def get_data_as_data_frame(self):
        try:
            # List of all columns expected by the preprocessor (from data_transformation.py)
            numerical_columns = [
                'CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_GOODS_PRICE', 
                'REGION_POPULATION_RELATIVE', 'DAYS_BIRTH', 'DAYS_EMPLOYED', 'DAYS_REGISTRATION', 
                'DAYS_ID_PUBLISH', 'OWN_CAR_AGE', 'FLAG_MOBIL', 'FLAG_EMP_PHONE', 'FLAG_WORK_PHONE', 
                'FLAG_CONT_MOBILE', 'FLAG_PHONE', 'FLAG_EMAIL', 'CNT_FAM_MEMBERS', 'REGION_RATING_CLIENT', 
                'REGION_RATING_CLIENT_W_CITY', 'HOUR_APPR_PROCESS_START', 'REG_REGION_NOT_LIVE_REGION', 
                'REG_REGION_NOT_WORK_REGION', 'LIVE_REGION_NOT_WORK_REGION', 'REG_CITY_NOT_LIVE_CITY', 
                'REG_CITY_NOT_WORK_CITY', 'LIVE_CITY_NOT_WORK_CITY', 'EXT_SOURCE_1', 'EXT_SOURCE_2', 
                'EXT_SOURCE_3', 'APARTMENTS_AVG', 'BASEMENTAREA_AVG', 'YEARS_BEGINEXPLUATATION_AVG', 
                'YEARS_BUILD_AVG', 'COMMONAREA_AVG', 'ELEVATORS_AVG', 'ENTRANCES_AVG', 'FLOORSMAX_AVG', 
                'FLOORSMIN_AVG', 'LANDAREA_AVG', 'LIVINGAPARTMENTS_AVG', 'LIVINGAREA_AVG', 
                'NONLIVINGAPARTMENTS_AVG', 'NONLIVINGAREA_AVG', 'APARTMENTS_MODE', 'BASEMENTAREA_MODE', 
                'YEARS_BEGINEXPLUATATION_MODE', 'YEARS_BUILD_MODE', 'COMMONAREA_MODE', 'ELEVATORS_MODE', 
                'ENTRANCES_MODE', 'FLOORSMAX_MODE', 'FLOORSMIN_MODE', 'LANDAREA_MODE', 'LIVINGAPARTMENTS_MODE', 
                'LIVINGAREA_MODE', 'NONLIVINGAPARTMENTS_MODE', 'NONLIVINGAREA_MODE', 'APARTMENTS_MEDI', 
                'BASEMENTAREA_MEDI', 'YEARS_BEGINEXPLUATATION_MEDI', 'YEARS_BUILD_MEDI', 'COMMONAREA_MEDI', 
                'ELEVATORS_MEDI', 'ENTRANCES_MEDI', 'FLOORSMAX_MEDI', 'FLOORSMIN_MEDI', 'LANDAREA_MEDI', 
                'LIVINGAPARTMENTS_MEDI', 'LIVINGAREA_MEDI', 'NONLIVINGAPARTMENTS_MEDI', 'NONLIVINGAREA_MEDI', 
                'TOTALAREA_MODE', 'OBS_30_CNT_SOCIAL_CIRCLE', 'DEF_30_CNT_SOCIAL_CIRCLE', 
                'OBS_60_CNT_SOCIAL_CIRCLE', 'DEF_60_CNT_SOCIAL_CIRCLE', 'DAYS_LAST_PHONE_CHANGE', 
                'FLAG_DOCUMENT_2', 'FLAG_DOCUMENT_3', 'FLAG_DOCUMENT_4', 'FLAG_DOCUMENT_5', 'FLAG_DOCUMENT_6', 
                'FLAG_DOCUMENT_7', 'FLAG_DOCUMENT_8', 'FLAG_DOCUMENT_9', 'FLAG_DOCUMENT_10', 'FLAG_DOCUMENT_11', 
                'FLAG_DOCUMENT_12', 'FLAG_DOCUMENT_13', 'FLAG_DOCUMENT_14', 'FLAG_DOCUMENT_15', 'FLAG_DOCUMENT_16', 
                'FLAG_DOCUMENT_17', 'FLAG_DOCUMENT_18', 'FLAG_DOCUMENT_19', 'FLAG_DOCUMENT_20', 'FLAG_DOCUMENT_21', 
                'AMT_REQ_CREDIT_BUREAU_HOUR', 'AMT_REQ_CREDIT_BUREAU_DAY', 'AMT_REQ_CREDIT_BUREAU_WEEK', 
                'AMT_REQ_CREDIT_BUREAU_MON', 'AMT_REQ_CREDIT_BUREAU_QRT', 'AMT_REQ_CREDIT_BUREAU_YEAR'
            ]
            
            categorical_columns = [
                'NAME_CONTRACT_TYPE', 'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 
                'NAME_TYPE_SUITE', 'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 
                'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE', 
                'WEEKDAY_APPR_PROCESS_START', 'ORGANIZATION_TYPE', 'FONDKAPREMONT_MODE', 
                'HOUSETYPE_MODE', 'WALLSMATERIAL_MODE', 'EMERGENCYSTATE_MODE'
            ]

            all_columns = numerical_columns + categorical_columns
            
            # Create a dictionary with None for all columns
            input_data = {col: [None] for col in all_columns}
            
            # Populate the known 10 features
            input_data['EXT_SOURCE_2'] = [self.EXT_SOURCE_2]
            input_data['EXT_SOURCE_3'] = [self.EXT_SOURCE_3]
            input_data['NAME_EDUCATION_TYPE'] = [self.NAME_EDUCATION_TYPE]
            input_data['NAME_INCOME_TYPE'] = [self.NAME_INCOME_TYPE]
            input_data['OCCUPATION_TYPE'] = [self.OCCUPATION_TYPE]
            input_data['FLAG_OWN_CAR'] = [self.FLAG_OWN_CAR]
            input_data['CODE_GENDER'] = [self.CODE_GENDER]
            input_data['FLAG_DOCUMENT_3'] = [self.FLAG_DOCUMENT_3]
            input_data['DAYS_EMPLOYED'] = [self.DAYS_EMPLOYED]
            input_data['ORGANIZATION_TYPE'] = [self.ORGANIZATION_TYPE]
            
            return pd.DataFrame(input_data)

        except Exception as e:
            raise CustomException(e, sys)