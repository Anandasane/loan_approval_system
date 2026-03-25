"""
Loan Approval System - Flask Application
Loads the trained model and serves the web interface
"""

import pandas as pd
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load model and preprocessing objects
def load_model_and_encoders():
    """Load the trained model, encoders, and feature columns"""
    with open('loan_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    with open('feature_cols.pkl', 'rb') as f:
        feature_cols = pickle.load(f)
    return model, encoders, feature_cols

# Load at startup
model, encoders, feature_cols = load_model_and_encoders()

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle loan prediction requests"""
    try:
        # Get input data from request
        data = request.get_json()
        
        # Create DataFrame from input
        input_df = pd.DataFrame([data])
        
        # Ensure columns match training order
        for col in feature_cols:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[feature_cols]
        
        # Make prediction
        prediction = model.predict(input_df)
        prediction_proba = model.predict_proba(input_df)
        
        # Get the prediction result
        result = 'Approved' if prediction[0] == 1 else 'Rejected'
        confidence = float(max(prediction_proba[0])) * 100
        
        return jsonify({
            'prediction': result,
            'confidence': round(confidence, 2)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
