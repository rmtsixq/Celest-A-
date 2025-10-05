"""
TOI Dataset Preprocessing Pipeline
=================================

This module handles preprocessing for the TESS Objects of Interest (TOI) dataset.
Features include data cleaning, feature engineering, and preparation for ML models.

Dataset Features:
- Disposition (target): False Positive, Planet Candidate, Confirmed Planet
- Orbital Period: Planet orbital period in days
- Transit Duration: Transit duration in hours  
- Transit Depth: Transit depth in ppm
- Planet Radius: Planet radius in Earth radii
- Star Eff. Temp: Stellar effective temperature in Kelvin
- Stellar log: Stellar surface gravity (log g)
- Star Radius: Stellar radius in solar radii
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.impute import SimpleImputer, KNNImputer
import joblib
import warnings
warnings.filterwarnings('ignore')

class TOIPreprocessor:
    """
    Comprehensive preprocessing pipeline for TOI dataset
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.label_encoder = LabelEncoder()
        self.scaler = RobustScaler()
        self.imputer = KNNImputer(n_neighbors=5)
        self.feature_names = None
        self.is_fitted = False
        
    def load_data(self, filepath='Space Apps Data - TOI Data (1).csv'):
        """Load and perform initial data validation"""
        print("Loading TOI dataset...")
        df = pd.read_csv(filepath)
        print(f"Dataset shape: {df.shape}")
        print(f"Target distribution:\n{df['Disposition'].value_counts()}")
        return df
    
    def clean_data(self, df):
        """Clean and validate the dataset"""
        print("\nCleaning dataset...")
        df_clean = df.copy()
        
        def clean_transit_depth(x):
            if pd.isna(x):
                return np.nan
            try:
                return float(str(x).replace(',', ''))
            except (ValueError, TypeError):
                return np.nan
        
        df_clean['Transit Depth'] = df_clean['Transit Depth'].apply(clean_transit_depth)
        
        initial_shape = df_clean.shape[0]
        
        physical_cols = ['Orbital Period', 'Transit Duration', 'Transit Depth', 
                        'Planet Radius', 'Star Eff. Temp', 'Star Radius']
        
        for col in physical_cols:
            if col in df_clean.columns:
                df_clean = df_clean[
                    (df_clean[col] > 0) | df_clean[col].isna()
                ]
        
        
        for col in physical_cols:
            if col in df_clean.columns:
                values = df_clean[col].dropna()
                if len(values) > 0:
                    mean_val = values.mean()
                    std_val = values.std()
                    if std_val > 0:
                        lower_bound = mean_val - 5 * std_val
                        upper_bound = mean_val + 5 * std_val
                        df_clean = df_clean[
                            (df_clean[col] >= lower_bound) | 
                            (df_clean[col] <= upper_bound) |
                            df_clean[col].isna()
                        ]
        
        print(f"Removed {initial_shape - df_clean.shape[0]} invalid entries")
        print(f"Final dataset shape: {df_clean.shape}")
        
        return df_clean
    
    def engineer_features(self, df):
        """SADECE 7 temel feature kullan - ekstra feature engineering YOK!"""
        print("\nUsing only 7 core features (NO extra engineering)...")
        df_eng = df.copy()
        
        
        print(f"Core features only. Shape: {df_eng.shape}")
        
        return df_eng
    
    def prepare_features_target(self, df, is_training=True):
        """Prepare final features and target variables - SADECE 7 CORE FEATURE
        
        Args:
            df: Input dataframe
            is_training: If True, fit the label encoder. If False, use existing fitted encoder.
        """
  
        # Normalize disposition values to robustly handle abbreviations and variants
        def map_binary(disposition):
            if pd.isna(disposition):
                return np.nan
            val = str(disposition).strip().lower()
            # Positive (planet) classes: include common abbreviations seen in datasets
            positive_tokens = {"confirmed planet", "planet candidate", "pc", "cp", "kp", "apc"}
            negative_tokens = {"false positive", "fp", "fa"}
            if val in positive_tokens:
                return 1
            if val in negative_tokens:
                return 0
            # Heuristic fallback: if contains both words 'confirmed' and 'planet'
            if ("confirmed" in val and "planet" in val) or ("candidate" in val and "planet" in val):
                return 1
            if "false" in val and "positive" in val:
                return 0
            return np.nan
        
        if is_training:
            y = df['Disposition'].apply(map_binary)
            # Drop rows with unknown/NaN binary labels to ensure valid training
            if y.isna().any():
                valid_idx = ~y.isna()
                df = df.loc[valid_idx]
                y = y.loc[valid_idx]
            y_multi = self.label_encoder.fit_transform(df['Disposition'])
        else:
            try:
                y = df['Disposition'].apply(map_binary)
                y_multi = self.label_encoder.transform(df['Disposition'])
            except (ValueError, KeyError):
                y = pd.Series([0] * len(df))
                y_multi = np.array([0] * len(df))
        
        core_features = [
            'Orbital Period',
            'Transit Duration',
            'Transit Depth',
            'Planet Radius',
            'Star Eff. Temp',
            'Stellar log',
            'Star Radius'
        ]
        
        available_features = [f for f in core_features if f in df.columns]
        X = df[available_features].copy()
        
        self.feature_names = X.columns.tolist()
        
        print(f"✓ Using {X.shape[1]} CORE features: {self.feature_names}")
        print(f"Binary target distribution: {pd.Series(y).value_counts()}")
        print(f"Multi-class target distribution: {pd.Series(y_multi).value_counts()}")
        
        return X, y, y_multi
    
    def fit_transform(self, df):
        """Full preprocessing pipeline"""
        df_clean = self.clean_data(df)
        
        df_features = self.engineer_features(df_clean)
        
        X, y, y_multi = self.prepare_features_target(df_features, is_training=True)
        
        print(f"\nHandling missing values...")
        print(f"Missing values before imputation:\n{X.isnull().sum().sort_values(ascending=False)}")
        
        X_imputed = pd.DataFrame(
            self.imputer.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        print("Scaling features...")
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_imputed),
            columns=X.columns,
            index=X.index
        )
        
        self.is_fitted = True
        
        print("Preprocessing completed successfully!")
        return X_scaled, y, y_multi, df_clean
    
    def transform(self, df):
        """Transform new data using fitted preprocessor"""
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted first!")
        
        df_clean = df.copy()
        
        def clean_transit_depth(x):
            if pd.isna(x):
                return np.nan
            try:
                return float(str(x).replace(',', ''))
            except (ValueError, TypeError):
                return np.nan
        
        if 'Transit Depth' in df_clean.columns:
            df_clean['Transit Depth'] = df_clean['Transit Depth'].apply(clean_transit_depth)
        
        df_features = self.engineer_features(df_clean)
        X, y, y_multi = self.prepare_features_target(df_features, is_training=False)
        
        X_imputed = pd.DataFrame(
            self.imputer.transform(X),
            columns=X.columns,
            index=X.index
        )
        
        X_scaled = pd.DataFrame(
            self.scaler.transform(X_imputed),
            columns=X.columns,
            index=X.index
        )
        
        return X_scaled, y, y_multi
    
    def save_artifacts(self, filepath='artifacts/toi_preprocessor.joblib'):
        """Save the fitted preprocessor"""
        joblib.dump(self, filepath)
        print(f"Preprocessor saved to {filepath}")
    
    @classmethod
    def load_artifacts(cls, filepath='artifacts/toi_preprocessor.joblib'):
        """Load a fitted preprocessor"""
        return joblib.load(filepath)

def main():
    """Run the preprocessing pipeline"""
    print("=" * 50)
    print("TOI Dataset Preprocessing Pipeline")
    print("=" * 50)
    
    preprocessor = TOIPreprocessor(random_state=42)
    
    df = preprocessor.load_data()
    X, y, y_multi, df_clean = preprocessor.fit_transform(df)
    
    print(f"\nSaving processed data...")
    X.to_csv('X_processed_toi.csv', index=False)
    pd.DataFrame({'y_binary': y, 'y_multi': y_multi}).to_csv('y_data_toi.csv', index=False)
    df_clean.to_csv('toi_cleaned.csv', index=False)
    
    import os
    os.makedirs('artifacts', exist_ok=True)
    preprocessor.save_artifacts()
    
    print(f"\n" + "=" * 50)
    print("PREPROCESSING SUMMARY")
    print("=" * 50)
    print(f"Final dataset shape: {X.shape}")
    print(f"Features: {X.shape[1]}")
    print(f"Samples: {X.shape[0]}")
    print(f"Binary class distribution:\n{pd.Series(y).value_counts()}")
    print(f"Missing values handled: ✓")
    print(f"Feature engineering completed: ✓")
    print(f"Scaling applied: ✓")
    print(f"Artifacts saved: ✓")
    
    return X, y, y_multi, preprocessor

if __name__ == "__main__":
    X, y, y_multi, preprocessor = main()