# 🪐 TOI Exoplanet Detection System

**AI-Powered Classification System for TESS Objects of Interest**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Machine Learning](https://img.shields.io/badge/ML-CatBoost-brightgreen.svg)](#performance)

## 🎯 Overview

This project presents a **state-of-the-art machine learning system** for classifying TESS Objects of Interest (TOI) using NASA's Transiting Exoplanet Survey Satellite (TESS) data. Our approach leverages advanced feature engineering and the powerful CatBoost algorithm to distinguish between **confirmed planets**, **planet candidates**, and **false positives**.

### 🌟 Key Features

- **Advanced Feature Engineering**: 25+ engineered features from 7 base TOI parameters
- **Multi-Class Classification**: Handles Confirmed Planet, Planet Candidate, False Positive  
- **Binary Classification**: Optimized for Planet vs False Positive detection
- **Robust Preprocessing**: Intelligent handling of missing values and outliers
- **Interactive Web Interface**: Real-time TOI classification and exploration
- **Explainable AI**: Feature importance analysis for interpretable predictions

## 🏗️ System Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   TOI Raw Data  │    │  Feature Eng.    │    │  Classification │
│   (8 Features)  │───▶│  (25+ Features)  │───▶│   (CatBoost)    │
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

## 📊 Dataset Information

### TOI Dataset Features

The **TESS Objects of Interest (TOI)** dataset contains **16,582 objects** with the following features:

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

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- 4GB+ RAM recommended
- Internet connection for package installation

### Quick Start

```bash
# Clone the repository
git clone <your-repo-url>
cd toi-exoplanet-detection

# Install dependencies
pip install -r requirements.txt

# Run data preprocessing
python toi_data_preprocessing.py

# Train models
python toi_catboost_model.py

# Launch web interface
python toi_web_app.py
```

## 📁 Project Structure

```
toi-exoplanet-detection/
├── 📄 README.md                        # This file
├── 📄 requirements.txt                 # Python dependencies
├── 📄 Space Apps Data - TOI Data (1).csv  # TOI dataset
│
├── 🔧 Data Processing
│   ├── toi_data_preprocessing.py       # Feature engineering pipeline
│   └── toi_cleaned.csv                 # Processed dataset
│
├── 🤖 Models  
│   ├── toi_catboost_model.py          # CatBoost training & evaluation
│   └── models/                        # Trained model artifacts
│       ├── catboost_toi_binary.cbm    # Binary classifier
│       └── catboost_toi_multiclass.cbm # Multi-class classifier
│
├── 🌐 Web Interface
│   └── toi_web_app.py                 # Interactive Dash application
│
├── 💾 Outputs
│   ├── artifacts/                     # Preprocessor artifacts
│   ├── X_processed_toi.csv            # Processed features
│   ├── y_data_toi.csv                 # Target variables
│   └── *.png                          # Generated visualizations
│
└── 📋 Predictions
    ├── catboost_toi_predictions_binary.csv     # Binary predictions
    └── catboost_toi_predictions_multiclass.csv # Multi-class predictions
```

## 🔬 Technical Deep Dive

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

#### CatBoost Optimization
```python
# Binary Classification Parameters
params = {
    'iterations': 1500,
    'learning_rate': 0.1,
    'depth': 8,
    'l2_leaf_reg': 3.0,
    'bootstrap_type': 'Bayesian',
    'subsample': 0.8,
    'scale_pos_weight': 'auto',  # Handles class imbalance
    'eval_metric': 'AUC'
}

# Multi-Class Classification  
params_multiclass = {
    'loss_function': 'MultiClass',
    'eval_metric': 'MultiClass',
    'class_weights': 'balanced'  # Handles 3-class imbalance
}
```

#### Model Features
- **Automated Hyperparameter Tuning**: Optimized for TOI dataset characteristics
- **Class Imbalance Handling**: Balanced weights and sampling strategies
- **Early Stopping**: Prevents overfitting with validation monitoring
- **Cross-Validation**: Stratified K-fold for robust evaluation

## 📈 Performance Metrics

### Expected Performance Targets

| Metric | Binary Model | Multi-Class Model | Target |
|--------|--------------|-------------------|---------|
| **ROC-AUC** | > 0.90 | N/A | > 0.85 |
| **Precision@10** | > 95% | N/A | > 90% |
| **Recall** | > 85% | > 80% | > 80% |
| **F1-Score** | > 85% | > 75% | > 75% |

### Cross-Validation Strategy
- **Stratified K-Fold**: Maintains class proportions across folds
- **5-Fold CV**: Balance between variance and computational cost
- **Grouped Validation**: Prevents data leakage between related objects

## 🌐 Web Interface

Launch the interactive web application:

```bash
python toi_web_app.py
```

Access at **http://localhost:8050**

### Features:
- 🔮 **Real-time Classification**: Enter TOI parameters for instant predictions
- 📊 **Dataset Explorer**: Interactive statistics and visualizations  
- 📈 **Performance Dashboard**: Model metrics and evaluation plots
- 🧠 **Feature Analysis**: Importance rankings and explanations
- 📱 **Responsive Design**: Works on desktop and mobile devices

## 🎯 Use Cases & Applications

### For Astronomical Research
- **Discovery Pipeline**: Automated screening of TOI candidates
- **Follow-up Prioritization**: Rank objects for ground-based confirmation  
- **Resource Optimization**: Focus efforts on high-probability targets
- **Cross-Mission Analysis**: Unified framework for different surveys

### For Education & Outreach
- **Interactive Learning**: Understand exoplanet detection principles
- **Citizen Science**: Enable public participation in discovery process
- **Parameter Exploration**: Experiment with different physical scenarios
- **Transparent AI**: Explainable predictions build scientific trust

## 🔮 Future Enhancements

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

## 📚 Scientific Background & References

### Mission Context
- **TESS Mission**: [NASA's Transiting Exoplanet Survey Satellite](https://tess.mit.edu/)
- **TOI Catalog**: [TESS Objects of Interest](https://tess.mit.edu/toi-releases/)
- **ExoFOP-TESS**: [Follow-up Observing Program](https://exofop.ipac.caltech.edu/tess/)

### Technical References
- **CatBoost Algorithm**: Prokhorenkova et al. "CatBoost: unbiased boosting with categorical features" (2018)
- **Exoplanet Detection**: Winn, J. "Transits and Occultations" (2010)
- **Machine Learning in Astronomy**: Baron, D. "Machine learning in astronomy" (2019)

### Data Attribution
This project uses the **TESS Objects of Interest (TOI) catalog**, which is publicly available through NASA's Exoplanet Archive. We acknowledge the TESS mission team, MIT, and NASA for providing this invaluable dataset for exoplanet research.

## 🤝 Contributing

We welcome contributions from the astronomical and data science communities!

### Ways to Contribute
- 🐛 **Bug Reports**: Found an issue? Please report it!
- 🚀 **Feature Requests**: Suggest new capabilities or improvements
- 📊 **Model Improvements**: Better algorithms or feature engineering
- 📖 **Documentation**: Help improve guides and tutorials
- 🧪 **Validation**: Test with additional datasets or use cases

### Getting Started
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes and add tests
4. Commit your changes (`git commit -m 'Add amazing feature'`)
5. Push to the branch (`git push origin feature/amazing-feature`)
6. Open a Pull Request

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

## 🙋‍♂️ Contact & Support

**Project Maintainer**: TOI Detection Team  
📧 **Email**: contact@toi-detection.com  
🐙 **GitHub**: [@toi-detection](https://github.com/toi-detection)  
💬 **Issues**: [Project Issues](https://github.com/toi-detection/issues)  

---

**⭐ If this project helps your exoplanet research, please consider giving it a star on GitHub!**

---

*Built with ❤️ for the advancement of exoplanet science and the search for worlds beyond our solar system.*