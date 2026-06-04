from flask import Flask, request, render_template
import numpy as np
import pandas as pd

from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)
app = application

@app.route('/')
def index():
    return render_template('index.html') 

@app.route('/predict_datapoint', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('index.html')
    else:
        # Create CustomData object from form input
        data = CustomData(
            EXT_SOURCE_2=float(request.form.get('EXT_SOURCE_2')),
            EXT_SOURCE_3=float(request.form.get('EXT_SOURCE_3')),
            NAME_EDUCATION_TYPE=request.form.get('NAME_EDUCATION_TYPE'),
            NAME_INCOME_TYPE=request.form.get('NAME_INCOME_TYPE'),
            OCCUPATION_TYPE=request.form.get('OCCUPATION_TYPE'),
            FLAG_OWN_CAR=request.form.get('FLAG_OWN_CAR'),
            CODE_GENDER=request.form.get('CODE_GENDER'),
            FLAG_DOCUMENT_3=int(request.form.get('FLAG_DOCUMENT_3')),
            DAYS_EMPLOYED=float(request.form.get('DAYS_EMPLOYED')),
            ORGANIZATION_TYPE=request.form.get('ORGANIZATION_TYPE'),
        )
        
        # Convert to DataFrame
        pred_df = data.get_data_as_data_frame()
        print(pred_df)
        print("Before Prediction")

        # Run Prediction Pipeline
        predict_pipeline = PredictPipeline()
        preds, probs = predict_pipeline.predict(pred_df)
        
        print("mid Prediction")
        
        # Interpret result
        result = "Default" if preds[0] == 1 else "No Default"
        probability = round(probs[0] * 100, 2)
        
        return render_template('index.html', results=f"{result} (Risk: {probability}%)")

if __name__=="__main__":
    app.run(host="0.0.0.0", debug=True)