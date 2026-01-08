"""
Celest-A Exoplanet Classification API
=====================================

REST API for exoplanet classification using trained CatBoost models.
Supports both binary (Planet vs False Positive) and multiclass classification.

Endpoints:
- POST /api/predict - Single prediction
- POST /api/predict/batch - Batch predictions
- GET /api/health - Health check
- GET /api/models/info - Model information
"""

import os
import sys
import traceback
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import TOIPreprocessor for joblib loading
try:
    from toi_data_preprocessing import TOIPreprocessor
except ImportError:
    TOIPreprocessor = None
    print("[WARNING] Could not import TOIPreprocessor. Preprocessor loading will be skipped.")

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global variables for models
binary_model = None
multiclass_model = None
preprocessor = None
model_loaded = False

# Required features (7 core features)
REQUIRED_FEATURES = [
    'Orbital Period',
    'Transit Duration', 
    'Transit Depth',
    'Planet Radius',
    'Star Eff. Temp',
    'Stellar log',
    'Star Radius'
]

def load_models():
    """Load preprocessor and ML models"""
    global binary_model, multiclass_model, preprocessor, model_loaded
    
    try:
        # Load preprocessor (optional - we do feature engineering ourselves)
        preprocessor_path = 'artifacts/toi_preprocessor.joblib'
        if os.path.exists(preprocessor_path) and TOIPreprocessor is not None:
            try:
                preprocessor = joblib.load(preprocessor_path)
                print(f"[OK] Loaded preprocessor from {preprocessor_path}")
            except Exception as e:
                print(f"[WARNING] Could not load preprocessor: {e}")
                print("   Continuing without preprocessor (using built-in feature engineering)")
                preprocessor = None
        else:
            if not os.path.exists(preprocessor_path):
                print(f"[WARNING] Preprocessor not found at {preprocessor_path}")
            print("   Using built-in feature engineering (preprocessor not required)")
            preprocessor = None
        
        # Load binary model (try multiple paths)
        binary_paths = [
            'models/new_default_binary_model.pkl',
            'models/best_binary_catboost.cbm',
            'models/catboost_toi_binary.cbm',
            'models/catboost_toi_binary_new.pkl'
        ]
        
        binary_model = None
        for path in binary_paths:
            if os.path.exists(path):
                try:
                    if path.endswith('.cbm'):
                        binary_model = CatBoostClassifier()
                        binary_model.load_model(path)
                    else:
                        binary_model = joblib.load(path)
                    print(f"[OK] Loaded binary model from {path}")
                    break
                except Exception as e:
                    print(f"[WARNING] Failed to load {path}: {e}")
                    continue
        
        if binary_model is None:
            raise FileNotFoundError("No binary model found!")
        
        # Load multiclass model (try multiple paths)
        multiclass_paths = [
            'models/new_default_multiclass_model.pkl',
            'models/best_multiclass_xgboost.pkl',
            'models/catboost_toi_multiclass.cbm',
            'models/catboost_toi_multiclass_new.pkl'
        ]
        
        multiclass_model = None
        for path in multiclass_paths:
            if os.path.exists(path):
                try:
                    if path.endswith('.cbm'):
                        multiclass_model = CatBoostClassifier()
                        multiclass_model.load_model(path)
                    else:
                        multiclass_model = joblib.load(path)
                    print(f"[OK] Loaded multiclass model from {path}")
                    break
                except Exception as e:
                    print(f"[WARNING] Failed to load {path}: {e}")
                    continue
        
        if multiclass_model is None:
            raise FileNotFoundError("No multiclass model found!")
        
        model_loaded = True
        print("[OK] All models loaded successfully!")
        
    except Exception as e:
        print(f"[ERROR] Error loading models: {e}")
        traceback.print_exc()
        model_loaded = False
        raise

def engineer_features(df):
    """
    Engineer features exactly as in the web app and training pipeline.
    This matches the feature engineering in advanced_binary_optimization.py
    """
    X_base = df.copy()
    
    # Feature engineering
    X_base['Planet_to_Star_Ratio'] = X_base['Planet Radius'] / (X_base['Star Radius'] + 1e-10)
    X_base['Depth_Radius_Ratio'] = X_base['Transit Depth'] / (X_base['Planet Radius'] + 1e-10)
    X_base['Period_Duration_Ratio'] = X_base['Orbital Period'] / (X_base['Transit Duration'] + 1e-10)
    X_base['Log_Transit_Depth'] = np.log1p(X_base['Transit Depth'])
    X_base['Log_Orbital_Period'] = np.log1p(X_base['Orbital Period'])
    X_base['Log_Planet_Radius'] = np.log1p(X_base['Planet Radius'])
    X_base['Planet_Radius_Squared'] = X_base['Planet Radius'] ** 2
    X_base['Transit_Depth_Squared'] = X_base['Transit Depth'] ** 2
    X_base['Depth_Duration_Ratio'] = X_base['Transit Depth'] / (X_base['Transit Duration'] + 1e-10)
    X_base['Temp_Radius_Ratio'] = X_base['Star Eff. Temp'] / (X_base['Star Radius'] + 1e-10)
    X_base['Habitable_Zone_Indicator'] = np.where(
        (X_base['Orbital Period'] > 0.1) & (X_base['Orbital Period'] < 2.0) & 
        (X_base['Star Eff. Temp'] > 3000) & (X_base['Star Eff. Temp'] < 7000), 1, 0
    )
    
    # Ensure correct feature order
    expected_features = [
        'Orbital Period', 'Transit Duration', 'Transit Depth', 'Planet Radius', 
        'Star Eff. Temp', 'Stellar log', 'Star Radius', 'Planet_to_Star_Ratio', 
        'Depth_Radius_Ratio', 'Period_Duration_Ratio', 'Log_Transit_Depth', 
        'Log_Orbital_Period', 'Log_Planet_Radius', 'Planet_Radius_Squared',
        'Transit_Depth_Squared', 'Depth_Duration_Ratio', 'Temp_Radius_Ratio',
        'Habitable_Zone_Indicator'
    ]
    
    # Return only features that exist
    available_features = [f for f in expected_features if f in X_base.columns]
    return X_base[available_features]

def preprocess_input(data):
    """
    Preprocess input data for prediction.
    Accepts dict or list of dicts with the 7 core features.
    """
    if isinstance(data, dict):
        # Single prediction
        df = pd.DataFrame([data])
    elif isinstance(data, list):
        # Batch prediction
        df = pd.DataFrame(data)
    else:
        raise ValueError("Input must be a dict or list of dicts")
    
    # Validate required features
    missing_features = [f for f in REQUIRED_FEATURES if f not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")
    
    # Ensure correct data types
    for col in REQUIRED_FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Check for NaN values
    if df[REQUIRED_FEATURES].isnull().any().any():
        raise ValueError("Input contains NaN values. All features must be numeric.")
    
    # Engineer features
    X_engineered = engineer_features(df)
    
    return X_engineered

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': model_loaded,
        'message': 'Celest-A Exoplanet Classification API is running'
    }), 200

@app.route('/api/models/info', methods=['GET'])
def models_info():
    """Get information about loaded models"""
    if not model_loaded:
        return jsonify({
            'error': 'Models not loaded'
        }), 503
    
    info = {
        'binary_model': {
            'type': type(binary_model).__name__,
            'loaded': binary_model is not None
        },
        'multiclass_model': {
            'type': type(multiclass_model).__name__,
            'loaded': multiclass_model is not None
        },
        'preprocessor': {
            'loaded': preprocessor is not None
        },
        'required_features': REQUIRED_FEATURES,
        'feature_count': len(REQUIRED_FEATURES)
    }
    
    return jsonify(info), 200

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Single prediction endpoint
    
    Request body (JSON):
    {
        "Orbital Period": 10.5,
        "Transit Duration": 2.3,
        "Transit Depth": 500.0,
        "Planet Radius": 2.5,
        "Star Eff. Temp": 5500.0,
        "Stellar log": 4.5,
        "Star Radius": 1.0
    }
    
    Response:
    {
        "binary": {
            "prediction": 1,
            "label": "PLANET",
            "probabilities": {
                "false_positive": 0.1234,
                "planet": 0.8766
            }
        },
        "multiclass": {
            "prediction": 0,
            "label": "Confirmed Planet",
            "probabilities": {
                "Confirmed Planet": 0.5,
                "False Positive": 0.3,
                "Planet Candidate": 0.2
            }
        }
    }
    """
    if not model_loaded:
        return jsonify({
            'error': 'Models not loaded. Please check server logs.'
        }), 503
    
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({
                'error': 'No data provided. Please send JSON with the 7 required features.'
            }), 400
        
        # Preprocess input
        X_processed = preprocess_input(data)
        
        # Make predictions
        binary_pred = binary_model.predict(X_processed)[0]
        binary_proba = binary_model.predict_proba(X_processed)[0]
        
        multiclass_pred = multiclass_model.predict(X_processed)[0]
        multiclass_proba = multiclass_model.predict_proba(X_processed)[0]
        
        # Handle array outputs
        if hasattr(binary_pred, '__len__') and len(binary_pred) > 0:
            binary_pred = int(binary_pred[0])
        else:
            binary_pred = int(binary_pred)
        
        if hasattr(multiclass_pred, '__len__') and len(multiclass_pred) > 0:
            multiclass_pred = int(multiclass_pred[0])
        else:
            multiclass_pred = int(multiclass_pred)
        
        # Prepare response
        class_labels = ['Confirmed Planet', 'False Positive', 'Planet Candidate']
        
        response = {
            'binary': {
                'prediction': binary_pred,
                'label': 'PLANET' if binary_pred == 1 else 'FALSE POSITIVE',
                'probabilities': {
                    'false_positive': float(binary_proba[0]),
                    'planet': float(binary_proba[1]) if len(binary_proba) > 1 else float(binary_proba[0])
                }
            },
            'multiclass': {
                'prediction': int(multiclass_pred),
                'label': class_labels[int(multiclass_pred)] if int(multiclass_pred) < len(class_labels) else 'Unknown',
                'probabilities': {
                    class_labels[i]: float(multiclass_proba[i]) for i in range(len(multiclass_proba))
                }
            }
        }
        
        return jsonify(response), 200
        
    except ValueError as e:
        return jsonify({
            'error': str(e)
        }), 400
    except Exception as e:
        return jsonify({
            'error': f'Prediction failed: {str(e)}',
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    """
    Batch prediction endpoint
    
    Request body (JSON):
    {
        "data": [
            {
                "Orbital Period": 10.5,
                "Transit Duration": 2.3,
                ...
            },
            {
                "Orbital Period": 15.2,
                "Transit Duration": 3.1,
                ...
            }
        ]
    }
    
    Response:
    {
        "predictions": [
            {
                "binary": {...},
                "multiclass": {...}
            },
            ...
        ]
    }
    """
    if not model_loaded:
        return jsonify({
            'error': 'Models not loaded. Please check server logs.'
        }), 503
    
    try:
        # Get JSON data
        request_data = request.get_json()
        
        if not request_data or 'data' not in request_data:
            return jsonify({
                'error': 'No data provided. Please send JSON with "data" array containing feature objects.'
            }), 400
        
        data_list = request_data['data']
        
        if not isinstance(data_list, list) or len(data_list) == 0:
            return jsonify({
                'error': 'Data must be a non-empty array.'
            }), 400
        
        # Preprocess input
        X_processed = preprocess_input(data_list)
        
        # Make predictions
        binary_preds = binary_model.predict(X_processed)
        binary_probas = binary_model.predict_proba(X_processed)
        
        multiclass_preds = multiclass_model.predict(X_processed)
        multiclass_probas = multiclass_model.predict_proba(X_processed)
        
        # Prepare response
        class_labels = ['Confirmed Planet', 'False Positive', 'Planet Candidate']
        predictions = []
        
        for i in range(len(data_list)):
            binary_pred = int(binary_preds[i]) if hasattr(binary_preds[i], '__len__') and len(binary_preds[i]) > 0 else int(binary_preds[i])
            multiclass_pred = int(multiclass_preds[i]) if hasattr(multiclass_preds[i], '__len__') and len(multiclass_preds[i]) > 0 else int(multiclass_preds[i])
            
            binary_proba = binary_probas[i]
            multiclass_proba = multiclass_probas[i]
            
            predictions.append({
                'binary': {
                    'prediction': binary_pred,
                    'label': 'PLANET' if binary_pred == 1 else 'FALSE POSITIVE',
                    'probabilities': {
                        'false_positive': float(binary_proba[0]),
                        'planet': float(binary_proba[1]) if len(binary_proba) > 1 else float(binary_proba[0])
                    }
                },
                'multiclass': {
                    'prediction': int(multiclass_pred),
                    'label': class_labels[int(multiclass_pred)] if int(multiclass_pred) < len(class_labels) else 'Unknown',
                    'probabilities': {
                        class_labels[j]: float(multiclass_proba[j]) for j in range(len(multiclass_proba))
                    }
                }
            })
        
        response = {
            'count': len(predictions),
            'predictions': predictions
        }
        
        return jsonify(response), 200
        
    except ValueError as e:
        return jsonify({
            'error': str(e)
        }), 400
    except Exception as e:
        return jsonify({
            'error': f'Batch prediction failed: {str(e)}',
            'traceback': traceback.format_exc()
        }), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'error': 'Endpoint not found',
        'available_endpoints': [
            'GET /api/health',
            'GET /api/models/info',
            'POST /api/predict',
            'POST /api/predict/batch'
        ]
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'error': 'Internal server error',
        'message': str(error)
    }), 500

# Initialize models on startup
if __name__ == '__main__':
    print("=" * 60)
    print("Celest-A Exoplanet Classification API")
    print("=" * 60)
    print("Loading models...")
    
    try:
        load_models()
        print("\n" + "=" * 60)
        print("API Server Starting...")
        print("=" * 60)
        print("\nAvailable endpoints:")
        print("  GET  /api/health - Health check")
        print("  GET  /api/models/info - Model information")
        print("  POST /api/predict - Single prediction")
        print("  POST /api/predict/batch - Batch predictions")
        port = int(os.environ.get('PORT', 5000))
        print(f"\nServer running on http://0.0.0.0:{port}")
        print("=" * 60)
        
        app.run(host='0.0.0.0', port=port, debug=False)
    except Exception as e:
        print(f"\n[ERROR] Failed to start server: {e}")
        traceback.print_exc()
        sys.exit(1)
else:
    # For deployment (e.g., on Render, Heroku, etc.)
    # Models will be loaded when the module is imported
    try:
        load_models()
    except Exception as e:
        print(f"Warning: Failed to load models on import: {e}")
        print("Models will need to be loaded manually or server restarted.")
