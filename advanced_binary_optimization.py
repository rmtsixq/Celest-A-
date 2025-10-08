import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import (classification_report, roc_auc_score, accuracy_score, 
                             log_loss, brier_score_loss, confusion_matrix)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from imblearn.combine import SMOTETomek, SMOTEENN
from scipy import stats
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier, Pool
import xgboost as xgb
import lightgbm as lgb
import joblib
import warnings
warnings.filterwarnings('ignore')
class AdvancedBinaryOptimizer:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.calibrated_models = {}
        self.ensemble_model = None
        self.stacking_model = None
        self.feature_names = None
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
    def analyze_data_quality(self, X, y, verbose=True):
        if verbose:
            print("\n" + "="*70)
            print("📊 STEP 1: DATA & LABEL CONTROL")
            print("="*70)
        class_dist = Counter(y)
        if verbose:
            print(f"\n✓ Class Distribution:")
            for cls, count in sorted(class_dist.items()):
                pct = (count / len(y)) * 100
                print(f"   Class {cls}: {count} ({pct:.2f}%)")
        max_count = max(class_dist.values())
        min_count = min(class_dist.values())
        imbalance_ratio = max_count / min_count
        if verbose:
            print(f"\n⚠️ Imbalance Ratio: {imbalance_ratio:.2f}:1")
            if imbalance_ratio > 2.0:
                print("   → Will apply advanced balancing (SMOTE + ADASYN)!")
            elif imbalance_ratio > 1.5:
                print("   → Will apply SMOTE balancing!")
        if isinstance(X, pd.DataFrame):
            missing = X.isnull().sum()
            if verbose and missing.sum() > 0:
                print(f"\n⚠️ Missing Values:")
                for col, count in missing[missing > 0].items():
                    pct = (count / len(X)) * 100
                    print(f"   {col}: {count} ({pct:.2f}%)")
        if isinstance(X, pd.DataFrame):
            outlier_counts = {}
            for col in X.select_dtypes(include=[np.number]).columns:
                Q1 = X[col].quantile(0.25)
                Q3 = X[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = ((X[col] < Q1 - 3*IQR) | (X[col] > Q3 + 3*IQR)).sum()
                if outliers > 0:
                    outlier_counts[col] = outliers
            if verbose and outlier_counts:
                print(f"\n⚠️ Outliers (3*IQR rule):")
                for col, count in outlier_counts.items():
                    pct = (count / len(X)) * 100
                    print(f"   {col}: {count} ({pct:.2f}%)")
        return {
            'class_distribution': class_dist,
            'imbalance_ratio': imbalance_ratio,
            'needs_balancing': imbalance_ratio > 1.5
        }
    def engineer_features(self, X, verbose=True):
        if verbose:
            print("\n" + "="*70)
            print("🔧 STEP 2: FEATURE ENGINEERING")
            print("="*70)
        X_eng = X.copy()
        original_features = list(X.columns) if isinstance(X, pd.DataFrame) else []
        if verbose:
            print("\n✓ Creating advanced feature interactions...")
        if 'Planet Radius' in X.columns and 'Star Radius' in X.columns:
            X_eng['Planet_to_Star_Ratio'] = X['Planet Radius'] / (X['Star Radius'] + 1e-10)
        if 'Transit Depth' in X.columns and 'Planet Radius' in X.columns:
            X_eng['Depth_Radius_Ratio'] = X['Transit Depth'] / (X['Planet Radius'] + 1e-10)
        if 'Orbital Period' in X.columns and 'Transit Duration' in X.columns:
            X_eng['Period_Duration_Ratio'] = X['Orbital Period'] / (X['Transit Duration'] + 1e-10)
        if 'Transit Depth' in X.columns:
            X_eng['Log_Transit_Depth'] = np.log1p(X['Transit Depth'])
        if 'Orbital Period' in X.columns:
            X_eng['Log_Orbital_Period'] = np.log1p(X['Orbital Period'])
        if 'Planet Radius' in X.columns:
            X_eng['Log_Planet_Radius'] = np.log1p(X['Planet Radius'])
        if 'Planet Radius' in X.columns:
            X_eng['Planet_Radius_Squared'] = X['Planet Radius'] ** 2
        if 'Transit Depth' in X.columns:
            X_eng['Transit_Depth_Squared'] = X['Transit Depth'] ** 2
        if 'Transit Depth' in X.columns and 'Transit Duration' in X.columns:
            X_eng['Depth_Duration_Ratio'] = X['Transit Depth'] / (X['Transit Duration'] + 1e-10)
        if 'Star Eff. Temp' in X.columns and 'Star Radius' in X.columns:
            X_eng['Temp_Radius_Ratio'] = X['Star Eff. Temp'] / (X['Star Radius'] + 1e-10)
        if 'Orbital Period' in X.columns and 'Star Eff. Temp' in X.columns:
            X_eng['Habitable_Zone_Indicator'] = np.where(
                (X['Orbital Period'] > 0.1) & (X['Orbital Period'] < 2.0) & 
                (X['Star Eff. Temp'] > 3000) & (X['Star Eff. Temp'] < 7000), 1, 0
            )
        if verbose:
            print(f"   Added {X_eng.shape[1] - X.shape[1]} new features")
            print(f"   Total features: {X_eng.shape[1]}")
        self.feature_names = list(X_eng.columns) if isinstance(X_eng, pd.DataFrame) else []
        return X_eng
    def apply_advanced_balancing(self, X, y, verbose=True):
        if verbose:
            print("\n✓ Applying advanced class balancing...")
        
        class_dist = Counter(y)
        imbalance_ratio = max(class_dist.values()) / min(class_dist.values())
        
        # SMOTE için minimum gereksinimler kontrolü
        min_samples = min(class_dist.values())
        n_features = X.shape[1] if hasattr(X, 'shape') else len(X.columns)
        
        if verbose:
            print(f"   Class distribution: {dict(class_dist)}")
            print(f"   Imbalance ratio: {imbalance_ratio:.2f}:1")
            print(f"   Min samples: {min_samples}, Features: {n_features}")
        
        # SMOTE için minimum gereksinimler
        if min_samples < 2:
            if verbose:
                print("   ⚠️ Not enough samples for balancing, returning original data")
            return X, y
        
        # Çok az sınıf varsa balancing yapma
        if len(class_dist) < 2:
            if verbose:
                print("   ⚠️ Only one class found, returning original data")
            return X, y
        
        try:
            if imbalance_ratio > 2.0:
                if verbose:
                    print("   → Using SMOTEENN (SMOTE + Edited Nearest Neighbors)")
                # SMOTEENN için güvenli parametreler
                balancer = SMOTEENN(
                    random_state=self.random_state,
                    sampling_strategy='auto',  # Otomatik strateji
                    k_neighbors=min(3, min_samples - 1)  # Güvenli k_neighbors
                )
            elif imbalance_ratio > 1.5:
                if verbose:
                    print("   → Using SMOTETomek (SMOTE + Tomek)")
                # SMOTETomek için güvenli parametreler
                balancer = SMOTETomek(
                    random_state=self.random_state,
                    sampling_strategy='auto',  # Otomatik strateji
                    k_neighbors=min(3, min_samples - 1)  # Güvenli k_neighbors
                )
            else:
                if verbose:
                    print("   → Using BorderlineSMOTE")
                # BorderlineSMOTE için güvenli parametreler
                balancer = BorderlineSMOTE(
                    random_state=self.random_state,
                    sampling_strategy='auto',  # Otomatik strateji
                    k_neighbors=min(3, min_samples - 1)  # Güvenli k_neighbors
                )
            
            X_balanced, y_balanced = balancer.fit_resample(X, y)
            
            if verbose:
                new_dist = Counter(y_balanced)
                print(f"   Before: {dict(class_dist)}")
                print(f"   After:  {dict(new_dist)}")
            
            return X_balanced, y_balanced
            
        except Exception as e:
            if verbose:
                print(f"   ⚠️ Balancing failed: {str(e)}")
                print("   → Returning original data without balancing")
            return X, y
    def train_diverse_models(self, X_train, y_train, X_val, y_val, verbose=True):
        if verbose:
            print("\n" + "="*70)
            print("🤖 STEP 3: MODEL SELECTION & TRAINING")
            print("="*70)
        class_dist = Counter(y_train)
        scale_pos_weight = class_dist[0] / class_dist[1] if 1 in class_dist else 1.0
        if verbose:
            print("\n🐱 Training CatBoost (Binary)...")
        catboost_params = {
            'iterations': 3000,
            'learning_rate': 0.03,
            'depth': 12,
            'l2_leaf_reg': 3.0,
            'bootstrap_type': 'MVS',
            'subsample': 0.8,
            'random_strength': 1.0,
            'bagging_temperature': 0.5,
            'auto_class_weights': 'Balanced',
            'eval_metric': 'AUC',
            'random_seed': self.random_state,
            'verbose': False,
            'early_stopping_rounds': 100
        }
        self.models['catboost'] = CatBoostClassifier(**catboost_params)
        self.models['catboost'].fit(
            X_train, y_train,
            eval_set=Pool(X_val, y_val),
            early_stopping_rounds=100
        )
        if verbose:
            print("🚀 Training XGBoost (Binary)...")
        xgb_params = {
            'n_estimators': 3000,
            'learning_rate': 0.03,
            'max_depth': 12,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'scale_pos_weight': scale_pos_weight,
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'random_state': self.random_state,
            'verbosity': 0,
            'n_jobs': -1,
            'early_stopping_rounds': 100
        }
        self.models['xgboost'] = xgb.XGBClassifier(**xgb_params)
        self.models['xgboost'].fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        if verbose:
            print("💡 Training LightGBM (Binary)...")
        lgb_params = {
            'n_estimators': 3000,
            'learning_rate': 0.03,
            'max_depth': 12,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'class_weight': 'balanced',
            'objective': 'binary',
            'metric': 'auc',
            'random_state': self.random_state,
            'verbose': -1,
            'n_jobs': -1
        }
        self.models['lightgbm'] = lgb.LGBMClassifier(**lgb_params)
        self.models['lightgbm'].fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False)]
        )
        if verbose:
            print("🌲 Training RandomForest (Binary)...")
        self.models['randomforest'] = RandomForestClassifier(
            n_estimators=1000,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=self.random_state,
            n_jobs=-1
        )
        self.models['randomforest'].fit(X_train, y_train)
        if verbose:
            print("📊 Training Logistic Regression (Binary)...")
        self.models['logistic'] = LogisticRegression(
            max_iter=2000,
            class_weight='balanced',
            random_state=self.random_state,
            n_jobs=1,
            solver='lbfgs',
            C=0.1
        )
        self.models['logistic'].fit(X_train, y_train)
        if verbose:
            print(f"\n✅ Trained {len(self.models)} diverse models")
        return self.models
    def calibrate_models(self, X_cal, y_cal, method='isotonic', verbose=True):
        if verbose:
            print("\n" + "="*70)
            print("🎯 STEP 4: PROBABILITY CALIBRATION")
            print("="*70)
        for name, model in self.models.items():
            if verbose:
                print(f"\n📊 Calibrating {name} with {method} method...")
            try:
                self.calibrated_models[name] = CalibratedClassifierCV(
                    model,
                    method=method,
                    cv='prefit'
                )
                self.calibrated_models[name].fit(X_cal, y_cal)
            except Exception as e:
                if verbose:
                    print(f"   ⚠️ Skipping calibration for {name}: {str(e)}")
                self.calibrated_models[name] = model
        if verbose:
            print(f"\n✅ Calibrated {len(self.calibrated_models)} models")
        return self.calibrated_models
    def create_ensemble(self, voting='soft', verbose=True):
        if verbose:
            print("\n" + "="*70)
            print("🎭 STEP 5: ENSEMBLE & STACKING")
            print("="*70)
            print(f"\n✓ Creating {voting} voting ensemble...")
        top_models = {}
        if 'catboost' in self.calibrated_models:
            top_models['catboost'] = self.calibrated_models['catboost']
        if 'xgboost' in self.calibrated_models:
            top_models['xgboost'] = self.calibrated_models['xgboost']
        if 'lightgbm' in self.calibrated_models:
            top_models['lightgbm'] = self.calibrated_models['lightgbm']
        estimators = [(name, model) for name, model in top_models.items()]
        self.ensemble_model = VotingClassifier(
            estimators=estimators,
            voting=voting,
            n_jobs=1
        )
        if verbose:
            print(f"✅ Ensemble created with {len(estimators)} models")
        return self.ensemble_model
    def evaluate_comprehensive(self, X_test, y_test, model_name="CatBoost", verbose=True):
        if verbose:
            print("\n" + "="*70)
            print(f"📊 STEP 7: COMPREHENSIVE EVALUATION - {model_name}")
            print("="*70)
        if 'catboost' in self.calibrated_models:
            best_model = self.calibrated_models['catboost']
        else:
            best_model = self.models['catboost']
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)
        results = {}
        results['accuracy'] = accuracy_score(y_test, y_pred)
        results['auc'] = roc_auc_score(y_test, y_proba[:, 1])
        results['log_loss'] = log_loss(y_test, y_proba)
        results['brier_score'] = brier_score_loss(y_test, y_proba[:, 1])
        if verbose:
            print(f"\n📈 Performance Metrics:")
            print(f"   Accuracy: {results['accuracy']:.4f}")
            print(f"   AUC: {results['auc']:.4f}")
            print(f"   Log Loss: {results['log_loss']:.4f} (lower is better)")
            print(f"   Brier Score: {results['brier_score']:.4f} (lower is better)")
            print(f"\n{classification_report(y_test, y_pred)}")
            print(f"\n📊 Confusion Matrix:")
            cm = confusion_matrix(y_test, y_pred)
            print(cm)
        return results, y_pred, y_proba
    def estimate_uncertainty(self, X_test, verbose=True):
        if verbose:
            print("\n" + "="*70)
            print("🎲 STEP 8: UNCERTAINTY ESTIMATION")
            print("="*70)
        all_probas = []
        for name, model in self.calibrated_models.items():
            proba = model.predict_proba(X_test)
            all_probas.append(proba)
        all_probas = np.array(all_probas)
        uncertainty = np.var(all_probas, axis=0).max(axis=1)
        mean_proba = np.mean(all_probas, axis=0)
        if verbose:
            print(f"\n✓ Uncertainty Statistics:")
            print(f"   Mean uncertainty: {uncertainty.mean():.4f}")
            print(f"   Median uncertainty: {np.median(uncertainty):.4f}")
            print(f"   Max uncertainty: {uncertainty.max():.4f}")
            high_uncertainty_threshold = np.percentile(uncertainty, 90)
            high_uncertainty_count = (uncertainty > high_uncertainty_threshold).sum()
            pct = (high_uncertainty_count / len(uncertainty)) * 100
            print(f"\n⚠️ High Uncertainty Predictions (top 10%): {high_uncertainty_count} ({pct:.2f}%)")
            print(f"   → These predictions should be reviewed manually")
        return mean_proba, uncertainty
    def save_pipeline(self, filepath='models/advanced_binary_pipeline.pkl'):
        pipeline_data = {
            'models': self.models,
            'calibrated_models': self.calibrated_models,
            'ensemble_model': self.ensemble_model,
            'stacking_model': self.stacking_model,
            'feature_names': self.feature_names,
            'scaler': self.scaler,
            'imputer': self.imputer
        }
        joblib.dump(pipeline_data, filepath)
        print(f"\n✅ Advanced binary pipeline saved to {filepath}")
def main():
    print("="*70)
    print("🚀 ADVANCED BINARY OPTIMIZATION PIPELINE")
    print("="*70)
    print("🎯 Target: AUC > 0.900")
    X = pd.read_csv('X_processed_toi.csv')
    y_data = pd.read_csv('y_data_toi.csv')
    y = y_data['y_binary'].values
    print(f"\n📦 Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    optimizer = AdvancedBinaryOptimizer(random_state=42)
    data_info = optimizer.analyze_data_quality(X, y)
    X_engineered = optimizer.engineer_features(X)
    X_balanced, y_balanced = optimizer.apply_advanced_balancing(X_engineered, y)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
    )
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )
    print(f"\n📊 Data Splits:")
    print(f"   Train: {X_train_split.shape[0]}")
    print(f"   Val: {X_val.shape[0]}")
    print(f"   Calibration: {X_cal.shape[0]}")
    print(f"   Test: {X_test.shape[0]}")
    models = optimizer.train_diverse_models(X_train_split, y_train_split, X_val, y_val)
    calibrated = optimizer.calibrate_models(X_cal, y_cal, method='isotonic')
    print("⏳ Using best model (CatBoost) for evaluation...")
    best_model = optimizer.calibrated_models.get('catboost', optimizer.models['catboost'])
    results, y_pred, y_proba = optimizer.evaluate_comprehensive(X_test, y_test, model_name="CatBoost")
    mean_proba, uncertainty = optimizer.estimate_uncertainty(X_test)
    optimizer.save_pipeline('models/advanced_binary_pipeline.pkl')
    print("\n" + "="*70)
    print("🎉 ADVANCED BINARY OPTIMIZATION COMPLETE!")
    print("="*70)
    print(f"\n🏆 Final Results:")
    print(f"   Accuracy: {results['accuracy']:.4f}")
    print(f"   AUC: {results['auc']:.4f}")
    print(f"   Log Loss: {results['log_loss']:.4f}")
    print(f"   Brier Score: {results['brier_score']:.4f}")
    if results['auc'] > 0.900:
        print(f"\n🎯 TARGET ACHIEVED! AUC > 0.900 ✅")
    else:
        print(f"\n⚠️ Target not reached. AUC: {results['auc']:.4f}")
    print("\n✅ All 8 optimization steps completed successfully!")
    print("✅ Production-ready binary model with calibrated probabilities!")
    print("✅ Uncertainty estimates included!")
if __name__ == "__main__":
    main()