# Celest-A Exoplanet Classification API

REST API for exoplanet classification using trained CatBoost models. This API provides endpoints for both binary (Planet vs False Positive) and multiclass (Confirmed Planet, Planet Candidate, False Positive) classification.

## Features

- ✅ Single prediction endpoint
- ✅ Batch prediction endpoint  
- ✅ Health check and model information
- ✅ Automatic feature engineering
- ✅ Error handling and validation
- ✅ CORS enabled for web applications

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Start the API Server

```bash
python api/index.py
```

The server will start on `http://localhost:5000`

### 3. Test the API

```bash
python api/test_api.py
```

## API Endpoints

### Health Check

**GET** `/api/health`

Check if the API is running and models are loaded.

**Response:**
```json
{
  "status": "healthy",
  "models_loaded": true,
  "message": "Celest-A Exoplanet Classification API is running"
}
```

### Model Information

**GET** `/api/models/info`

Get information about loaded models.

**Response:**
```json
{
  "binary_model": {
    "type": "CatBoostClassifier",
    "loaded": true
  },
  "multiclass_model": {
    "type": "CatBoostClassifier",
    "loaded": true
  },
  "preprocessor": {
    "loaded": true
  },
  "required_features": [
    "Orbital Period",
    "Transit Duration",
    "Transit Depth",
    "Planet Radius",
    "Star Eff. Temp",
    "Stellar log",
    "Star Radius"
  ],
  "feature_count": 7
}
```

### Single Prediction

**POST** `/api/predict`

Make a single exoplanet classification prediction.

**Request Body:**
```json
{
  "Orbital Period": 10.5,
  "Transit Duration": 2.3,
  "Transit Depth": 500.0,
  "Planet Radius": 2.5,
  "Star Eff. Temp": 5500.0,
  "Stellar log": 4.5,
  "Star Radius": 1.0
}
```

**Response:**
```json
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
```

### Batch Prediction

**POST** `/api/predict/batch`

Make multiple predictions at once.

**Request Body:**
```json
{
  "data": [
    {
      "Orbital Period": 10.5,
      "Transit Duration": 2.3,
      "Transit Depth": 500.0,
      "Planet Radius": 2.5,
      "Star Eff. Temp": 5500.0,
      "Stellar log": 4.5,
      "Star Radius": 1.0
    },
    {
      "Orbital Period": 15.2,
      "Transit Duration": 3.1,
      "Transit Depth": 300.0,
      "Planet Radius": 1.8,
      "Star Eff. Temp": 6000.0,
      "Stellar log": 4.3,
      "Star Radius": 1.2
    }
  ]
}
```

**Response:**
```json
{
  "count": 2,
  "predictions": [
    {
      "binary": { ... },
      "multiclass": { ... }
    },
    {
      "binary": { ... },
      "multiclass": { ... }
    }
  ]
}
```

## Example Usage

### Python

```python
import requests
import json

# Single prediction
data = {
    "Orbital Period": 10.5,
    "Transit Duration": 2.3,
    "Transit Depth": 500.0,
    "Planet Radius": 2.5,
    "Star Eff. Temp": 5500.0,
    "Stellar log": 4.5,
    "Star Radius": 1.0
}

response = requests.post(
    "http://localhost:5000/api/predict",
    json=data
)

result = response.json()
print(f"Binary Prediction: {result['binary']['label']}")
print(f"Multiclass Prediction: {result['multiclass']['label']}")
```

### cURL

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Orbital Period": 10.5,
    "Transit Duration": 2.3,
    "Transit Depth": 500.0,
    "Planet Radius": 2.5,
    "Star Eff. Temp": 5500.0,
    "Stellar log": 4.5,
    "Star Radius": 1.0
  }'
```

### JavaScript (Fetch API)

```javascript
const data = {
  "Orbital Period": 10.5,
  "Transit Duration": 2.3,
  "Transit Depth": 500.0,
  "Planet Radius": 2.5,
  "Star Eff. Temp": 5500.0,
  "Stellar log": 4.5,
  "Star Radius": 1.0
};

fetch('http://localhost:5000/api/predict', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify(data)
})
.then(response => response.json())
.then(result => {
  console.log('Binary:', result.binary.label);
  console.log('Multiclass:', result.multiclass.label);
});
```

## Required Features

All endpoints require the following 7 core features:

| Feature | Description | Unit |
|---------|-------------|------|
| **Orbital Period** | Planet orbital period | days |
| **Transit Duration** | Duration of transit event | hours |
| **Transit Depth** | Depth of transit signal | ppm |
| **Planet Radius** | Estimated planet radius | Earth radii |
| **Star Eff. Temp** | Stellar effective temperature | Kelvin |
| **Stellar log** | Stellar surface gravity | log₁₀(cm/s²) |
| **Star Radius** | Stellar radius | Solar radii |

## Error Handling

The API returns appropriate HTTP status codes:

- **200**: Success
- **400**: Bad Request (missing/invalid features)
- **500**: Internal Server Error
- **503**: Service Unavailable (models not loaded)

Error responses include an `error` field with details:

```json
{
  "error": "Missing required features: ['Star Radius']"
}
```

## Deployment

### Using Gunicorn

```bash
gunicorn -w 4 -b 0.0.0.0:5000 api.index:app
```

### Environment Variables

- `PORT`: Server port (default: 5000)
- `HOST`: Server host (default: 0.0.0.0)

### Production Considerations

1. Use a production WSGI server (Gunicorn, uWSGI)
2. Set up proper logging
3. Add authentication/rate limiting if needed
4. Use environment variables for configuration
5. Set up monitoring and health checks

## Model Files

The API automatically tries to load models from these locations (in order):

**Binary Models:**
- `models/new_default_binary_model.pkl`
- `models/best_binary_catboost.cbm`
- `models/catboost_toi_binary.cbm`
- `models/catboost_toi_binary_new.pkl`

**Multiclass Models:**
- `models/new_default_multiclass_model.pkl`
- `models/best_multiclass_xgboost.pkl`
- `models/catboost_toi_multiclass.cbm`
- `models/catboost_toi_multiclass_new.pkl`

**Preprocessor:**
- `artifacts/toi_preprocessor.joblib`

## Feature Engineering

The API automatically performs feature engineering on the input data, matching the training pipeline:

- **Ratios**: Planet-to-Star ratio, Depth-Radius ratio, Period-Duration ratio
- **Log Transforms**: Log transforms of key features
- **Squared Features**: Squared values of radius and depth
- **Habitability Indicators**: Habitable zone classification

This ensures predictions are made with the same feature set used during training.

## License

MIT License - See main project README for details.


