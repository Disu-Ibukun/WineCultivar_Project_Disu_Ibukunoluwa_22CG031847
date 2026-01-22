from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the trained model and preprocessing objects
MODEL_PATH = 'model/wine_cultivar_model.pkl'
SCALER_PATH = 'model/scaler.pkl'
METADATA_PATH = 'model/metadata.pkl'

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    metadata = joblib.load(METADATA_PATH)
    print("✅ Model, scaler, and metadata loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model files: {e}")
    model = None
    scaler = None
    metadata = None

@app.route('/')
def home():
    """Render the home page with input form"""
    if metadata:
        return render_template('index.html', 
                             feature_names=metadata['feature_names'],
                             class_names=metadata['class_names'],
                             accuracy=metadata['test_accuracy'])
    else:
        return "Error: Model files not found. Please train the model first.", 500

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get form data
        alcohol = float(request.form['alcohol'])
        flavanoids = float(request.form['flavanoids'])
        color_intensity = float(request.form['color_intensity'])
        hue = float(request.form['hue'])
        proline = float(request.form['proline'])
        total_phenols = float(request.form['total_phenols'])
        
        # Prepare features in correct order
        features = np.array([[
            alcohol,
            flavanoids,
            color_intensity,
            hue,
            proline,
            total_phenols
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]
        
        # Get cultivar name
        cultivar_name = metadata['class_names'][prediction]
        
        # Get probabilities for all classes
        probabilities = {}
        for i, class_name in enumerate(metadata['class_names']):
            probabilities[class_name] = float(prediction_proba[i] * 100)
        
        # Get confidence
        confidence = float(prediction_proba[prediction] * 100)
        
        return jsonify({
            'success': True,
            'prediction': int(prediction),
            'cultivar_name': cultivar_name,
            'confidence': round(confidence, 2),
            'probabilities': probabilities
        })
        
    except ValueError as e:
        return jsonify({
            'success': False,
            'error': 'Invalid input values. Please enter numeric values only.'
        }), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None
    })

@app.route('/about')
def about():
    """About page with model information"""
    if metadata:
        return jsonify({
            'features': metadata['feature_names'],
            'classes': metadata['class_names'],
            'accuracy': metadata['test_accuracy'],
            'precision_weighted': metadata['test_precision_weighted'],
            'recall_weighted': metadata['test_recall_weighted'],
            'f1_weighted': metadata['test_f1_weighted'],
            'precision_macro': metadata['test_precision_macro'],
            'recall_macro': metadata['test_recall_macro'],
            'f1_macro': metadata['test_f1_macro']
        })
    else:
        return jsonify({'error': 'Metadata not available'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)