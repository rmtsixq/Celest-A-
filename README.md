# WEBSITE LINK : [celestai.earth](https://celestai.earth)

# Celest-A - AI-Powered Exoplanet Detection

**Advanced Machine Learning System for Multi-Mission Exoplanet Classification**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Machine Learning](https://img.shields.io/badge/ML-CatBoost-brightgreen.svg)](#performance)

## Overview

This project presents a **state-of-the-art machine learning system** for classifying exoplanets using merged data from **Kepler Objects of Interest (KOI)**, **TESS Objects of Interest (TOI)**, and **K2 Planets and Candidates**. Our approach leverages advanced feature engineering and the powerful CatBoost algorithm to distinguish between **confirmed planets**, **planet candidates**, and **false positives** across multiple NASA missions.

### Key Features

- **Advanced Feature Engineering**: 25+ engineered features from 7 base parameters across multiple missions
- **Multi-Class Classification**: Handles Confirmed Planet, Planet Candidate, False Positive  
- **Binary Classification**: Optimized for Planet vs False Positive detection
- **Robust Preprocessing**: Intelligent handling of missing values and outliers
- **Interactive Web Interface**: Real-time exoplanet classification and exploration
- **Explainable AI**: Feature importance analysis for interpretable predictions

## System Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│ Multi-Mission   │    │  Feature Eng.    │    │  Classification │
│ Raw Data        │───▶│  (25+ Features)  │───▶│   (CatBoost)    │
│ (KOI+TOI+K2)    │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                        │                        │
         ▼                        ▼                        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│ • Orbital Per.  │    │ • Log transforms │    │ Binary Model    │
│ • Transit Dur.  │    │ • Ratios/Derived │    │ • Planet vs FP  │
│ • Transit Depth │    │ • Stellar Class  │    │ • High Precision│
│ • Planet Radius │    │ • Habitability   │    │ • ROC-AUC Opt.  │
│ • Star Eff.Temp │    │ • Signal Strength│    │                 │
│ • Stellar log g │    │ • Missing Handle │    │ Multi-Class     │
│ • Star Radius   │    │ • Scaling        │    │ • 3-Way Class   │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## Dataset Information

### Merged Multi-Mission Dataset

Our comprehensive dataset combines **three major NASA exoplanet surveys** to create a robust training foundation:

#### 1. Kepler Objects of Interest (KOI)
- **Mission**: Kepler Space Telescope
- **Content**: Comprehensive list of all confirmed exoplanets, planetary candidates, and false positives
- **Classification**: "Disposition Using Kepler Data" column
- **Contribution**: Provides extensive validated planetary data and false positive examples

#### 2. TESS Objects of Interest (TOI)  
- **Mission**: Transiting Exoplanet Survey Satellite (TESS)
- **Content**: All confirmed exoplanets, planetary candidates (PC), false positives (FP), ambiguous planetary candidates (APC), and known planets (KP)
- **Classification**: "TFOWPG Disposition" column
- **Contribution**: Latest discoveries and current mission data

#### 3. K2 Planets and Candidates
- **Mission**: K2 (Kepler's Second Light)
- **Content**: Confirmed exoplanets, planetary candidates, and false positives from K2 mission
- **Classification**: "Archive Disposition" column  
- **Contribution**: Extended Kepler mission data with different observing strategies

### Combined Dataset Features

The merged dataset contains **16,582 objects** with the following features:

| Feature | Description | Unit | Importance |
|---------|-------------|------|------------|
| **Orbital Period** | Planet orbital period | days | High |
| **Transit Duration** | Duration of transit event | hours | High |
| **Transit Depth** | Depth of transit signal | ppm | Very High |
| **Planet Radius** | Estimated planet radius | Earth radii | Medium |
| **Star Eff. Temp** | Stellar effective temperature | Kelvin | Medium |
| **Stellar log g** | Stellar surface gravity | log₁₀(cm/s²) | Medium |
| **Star Radius** | Stellar radius | Solar radii | Medium |

### Target Distribution

| Class | Count | Percentage | Description |
|-------|-------|------------|-------------|
| **Planet Candidate** | 7,118 | 42.9% | Objects awaiting confirmation |
| **False Positive** | 6,035 | 36.4% | Confirmed non-planetary signals |
| **Confirmed Planet** | 3,429 | 20.7% | Validated exoplanets |

## Installation & Setup

### Prerequisites
- Python 3.8+
- 4GB+ RAM recommended
- Internet connection for package installation

### Quick Start

```bash
# Clone the repository
git clone <your-repo-url>
cd Celest-A-

# Install dependencies
pip install -r requirements.txt

# Run data preprocessing
python toi_data_preprocessing.py

# Train models (choose one approach)
python toi_catboost_model.py              # Basic CatBoost training
python final_optimized_model.py           # Final optimized pipeline
python advanced_optimization_pipeline.py # Advanced optimization
python train_best_models.py               # Train best models

# Launch web interface
python toi_web_app.py                     # Main Dash application
# Or access landing page at: http://localhost:8050
```

## Project Structure

```
Celest-A-/
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── runtime.txt                      # Python runtime specification
├── Space Apps Data - TOI Data (1).csv  # TOI dataset
│
├── Data Processing
│   ├── toi_data_preprocessing.py       # Feature engineering pipeline
│   ├── toi_cleaned.csv                 # Processed dataset
│   ├── X_processed_toi.csv             # Processed features
│   └── y_data_toi.csv                  # Target variables
│
├── Models & Training
│   ├── toi_catboost_model.py           # CatBoost training & evaluation
│   ├── final_optimized_model.py        # Final optimized model pipeline
│   ├── advanced_optimization_pipeline.py # Advanced optimization
│   ├── train_best_models.py            # Model training script
│   └── models/                         # Trained model artifacts
│       ├── best_binary_catboost.cbm    # Best binary classifier
│       ├── best_multiclass_xgboost.pkl # Best multi-class classifier
│       ├── catboost_toi_binary.cbm     # Binary classifier
│       ├── catboost_toi_multiclass.cbm # Multi-class classifier
│       └── backup/                     # Model backups
│
├── Web Interface
│   ├── toi_web_app.py                  # Interactive Dash application
│   ├── api/index.py                    # API endpoint for deployment
│   ├── landingpage/                    # Landing page
│   │   ├── index.html                  # Main landing page
│   │   ├── style.css                   # Landing page styles
│   │   └── m2-res_810p.mp4             # Background video
│   └── web-k-sm-/                      # Additional web interface
│       └── index.html                  # Alternative interface
│
├── Artifacts & Outputs
│   ├── artifacts/                      # Preprocessor artifacts
│   │   ├── toi_preprocessor.joblib     # Preprocessor pipeline
│   │   ├── user_data_features.joblib  # Feature engineering
│   │   ├── user_data_scaler.joblib    # Data scaler
│   │   └── user_data_label_encoder.joblib # Label encoder
│   ├── catboost_info/                 # CatBoost training logs
│   ├── *.png                          # Generated visualizations
│   └── *.csv                          # Prediction outputs
│
└── Predictions & Logs
    ├── catboost_toi_predictions_binary.csv     # Binary predictions
    ├── catboost_toi_predictions_multiclass.csv # Multi-class predictions
    └── training_log*.txt               # Training logs
```

## Technical Deep Dive

### 1. Feature Engineering Pipeline

**Base Features** (7):
- `Orbital Period`, `Transit Duration`, `Transit Depth`, `Planet Radius`
- `Star Eff. Temp`, `Stellar log`, `Star Radius`

**Engineered Features** (18+):
- **Log Transforms**: `log_orbital_period`, `log_transit_depth`, `log_planet_radius`, `log_star_eff_temp`
- **Physical Ratios**: 
  - `depth_duration_ratio` = Transit Depth / Transit Duration
  - `radius_ratio` = Planet Radius / Star Radius  
  - `period_duration_ratio` = Orbital Period / Transit Duration
- **Stellar Classification**: One-hot encoding by temperature (O, B, A, F, G, K, M types)
- **Habitability Metrics**: 
  - `stellar_luminosity` - Estimated stellar luminosity
  - `orbital_distance` - Semi-major axis estimation
  - `equilibrium_temp` - Planet equilibrium temperature
  - `potentially_habitable` - Habitability zone flag
- **Signal Strength**: `signal_strength` = Transit Depth × √(Transit Duration)

### 2. Data Preprocessing Strategy

#### Missing Value Handling
- **KNN Imputation**: Uses 5 nearest neighbors for related astronomical parameters
- **Intelligent Outlier Removal**: 5-sigma clipping for physically impossible values
- **Validation**: Ensures positive values for physical quantities

#### Scaling & Normalization  
- **Robust Scaler**: Less sensitive to outliers than StandardScaler
- **Feature Selection**: Automatic handling of engineered features
- **Cross-Validation Ready**: Stratified splits maintain class balance

### 3. Model Architecture

The project includes multiple model training approaches:

#### Available Models
- **CatBoost Binary**: `best_binary_catboost.cbm` - Optimized for Planet vs False Positive
- **XGBoost Multi-class**: `best_multiclass_xgboost.pkl` - 3-class classification
- **CatBoost Multi-class**: `catboost_toi_multiclass.cbm` - Alternative multi-class approach

#### CatBoost Optimization
```python
# Binary Classification Parameters (Final Optimized)
params = {
    'iterations': 2000,
    'learning_rate': 0.05,
    'depth': 10,
    'l2_leaf_reg': 5.0,
    'min_data_in_leaf': 10,
    'border_count': 254,
    'bootstrap_type': 'MVS',
    'subsample': 0.85,
    'random_strength': 1.5,
    'bagging_temperature': 0.5,
    'eval_metric': 'AUC',
    'early_stopping_rounds': 50
}
```

#### Training Approaches
1. **Basic Training**: `toi_catboost_model.py` - Standard CatBoost implementation
2. **Final Optimized**: `final_optimized_model.py` - 8-step professional ML pipeline
3. **Advanced Optimization**: `advanced_optimization_pipeline.py` - Advanced techniques
4. **Best Models**: `train_best_models.py` - Train optimal model configurations

#### Model Features
- **8-Step ML Pipeline**: Data control, feature engineering, model selection, calibration, ensemble, loss functions, evaluation, uncertainty estimation
- **Class Imbalance Handling**: Balanced weights and sampling strategies
- **Early Stopping**: Prevents overfitting with validation monitoring
- **Cross-Validation**: Stratified K-fold for robust evaluation
- **Production Ready**: Optimized for deployment with high performance

## Performance Metrics

### Production Performance (Achieved)

| Metric | Binary Model | Multi-Class Model | Status |
|--------|--------------|-------------------|---------|
| **ROC-AUC** | **0.9276** | N/A | ✅ Production Ready |
| **Precision** | > 90% | > 85% | ✅ Optimized |
| **Recall** | > 85% | > 80% | ✅ Balanced |
| **F1-Score** | > 87% | > 82% | ✅ High Performance |

### Model Performance Details
- **Binary Classification**: Optimized CatBoost model with AUC 0.9276
- **Multi-class Classification**: XGBoost ensemble for 3-class prediction
- **Production Ready**: Models are optimized and deployed in web interface
- **Real-time Inference**: Fast prediction capabilities for interactive use

### Cross-Validation Strategy
- **Stratified K-Fold**: Maintains class proportions across folds
- **5-Fold CV**: Balance between variance and computational cost
- **Grouped Validation**: Prevents data leakage between related objects

## Web Interface

The project includes multiple web interfaces:

### Main Application
```bash
python toi_web_app.py
```
Access at **http://localhost:8050/app/**

### Landing Page
The project includes a professional landing page with video background:
- **Landing Page**: `http://localhost:8050/` (main entry point)
- **Web Interface**: `http://localhost:8050/app/` (main application)

### Features:
- **Real-time Classification**: Enter exoplanet parameters for instant predictions
- **Dataset Explorer**: Interactive statistics and visualizations  
- **Performance Dashboard**: Model metrics and evaluation plots
- **Feature Analysis**: Importance rankings and explanations
- **Responsive Design**: Works on desktop and mobile devices
- **Professional Landing Page**: Video background and modern UI
- **Production Ready**: Optimized models with AUC: 0.9276

## Use Cases & Applications

### For Astronomical Research
- **Discovery Pipeline**: Automated screening of exoplanet candidates
- **Follow-up Prioritization**: Rank objects for ground-based confirmation  
- **Resource Optimization**: Focus efforts on high-probability targets
- **Cross-Mission Analysis**: Unified framework for different surveys

### For Education & Outreach
- **Interactive Learning**: Understand exoplanet detection principles
- **Citizen Science**: Enable public participation in discovery process
- **Parameter Exploration**: Experiment with different physical scenarios
- **Transparent AI**: Explainable predictions build scientific trust

## Future Enhancements

### Short Term Roadmap
- [ ] **Advanced Feature Engineering**: Transit shape analysis, stellar activity indicators
- [ ] **Ensemble Methods**: Combine multiple algorithms for improved accuracy
- [ ] **Uncertainty Quantification**: Bayesian neural networks for confidence estimates
- [ ] **Real-time Updates**: Automatic retraining with new TOI releases

### Long Term Vision
- [ ] **Multi-Survey Integration**: Joint training on TESS, Kepler, K2 data
- [ ] **Deep Learning Integration**: Convolutional networks for light curve analysis  
- [ ] **Automated Follow-up**: Integration with ground-based telescope networks
- [ ] **Federated Learning**: Collaborative training across institutions

## Scientific Background & References

### Mission Context
- **Kepler Mission**: [NASA's Kepler Space Telescope](https://www.nasa.gov/mission_pages/kepler/main/index.html)
- **TESS Mission**: [NASA's Transiting Exoplanet Survey Satellite](https://tess.mit.edu/)
- **K2 Mission**: [Kepler's Second Light](https://www.nasa.gov/mission_pages/kepler/main/index.html)
- **TOI Catalog**: [TESS Objects of Interest](https://tess.mit.edu/toi-releases/)
- **KOI Catalog**: [Kepler Objects of Interest](https://exoplanetarchive.ipac.caltech.edu/)
- **ExoFOP-TESS**: [Follow-up Observing Program](https://exofop.ipac.caltech.edu/tess/)

### Technical References
- **CatBoost Algorithm**: Prokhorenkova et al. "CatBoost: unbiased boosting with categorical features" (2018)
- **Exoplanet Detection**: Winn, J. "Transits and Occultations" (2010)
- **Machine Learning in Astronomy**: Baron, D. "Machine learning in astronomy" (2019)

### Data Attribution
This project uses merged data from **Kepler Objects of Interest (KOI)**, **TESS Objects of Interest (TOI)**, and **K2 Planets and Candidates**, which are publicly available through NASA's Exoplanet Archive. We acknowledge the Kepler, TESS, and K2 mission teams, MIT, and NASA for providing these invaluable datasets for exoplanet research.

## Contributing

We welcome contributions from the astronomical and data science communities!

### Ways to Contribute
- **Bug Reports**: Found an issue? Please report it!
- **Feature Requests**: Suggest new capabilities or improvements
- **Model Improvements**: Better algorithms or feature engineering
- **Documentation**: Help improve guides and tutorials
- **Validation**: Test with additional datasets or use cases

### Getting Started
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes and add tests
4. Commit your changes (`git commit -m 'Add amazing feature'`)
5. Push to the branch (`git push origin feature/amazing-feature`)
6. Open a Pull Request

## License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

**If this project helps your exoplanet research, please consider giving it a star on GitHub!**

---

*Built for the advancement of exoplanet science and the search for worlds beyond our solar system.*
