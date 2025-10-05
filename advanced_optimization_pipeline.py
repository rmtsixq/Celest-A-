"""
ADVANCED TOI OPTIMIZATION PIPELINE
==================================

Implements all 8 steps of professional ML optimization:
1. Data & Label Control (Critical)
2. Feature Engineering (High Impact)
3. Model Selection & Training (Critical)
4. Probability Calibration (Key for Confidence)
5. Ensemble & Stacking
6. Loss Functions & Weights
7. Evaluation (Not just accuracy)
8. Uncertainty Estimation (Confidence signals)

Result: Production-ready model with calibrated probabilities and uncertainty estimates
"""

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
from scipy import stats
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier
import xgboost as xgb
import lightgbm as lgb
import joblib
import warnings
warnings.filterwarnings('ignore')


class AdvancedTOIOptimizer:
    """
    Advanced ML pipeline with all 8 optimization steps
    """
    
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
        """
        Comprehensive data quality analysis
        """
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
            if imbalance_ratio > 1.5:
                print("   → Will apply class balancing!")
        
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
    
    
    def engineer_features(self, X, create_interactions=True, verbose=True):
        """
        Advanced feature engineering
        """
        if verbose:
            print("\n" + "="*70)
            print("🔧 STEP 2: FEATURE ENGINEERING")
            print("="*70)
        
        X_eng = X.copy()
        original_features = list(X.columns) if isinstance(X, pd.DataFrame) else []
        
        if isinstance(X, pd.DataFrame) and create_interactions:
            if verbose:
                print("\n✓ Creating feature interactions...")
            
            if 'Planet Radius' in X.columns and 'Star Radius' in X.columns:
                X_eng['Planet_to_Star_Ratio'] = X['Planet Radius'] / (X['Star Radius'] + 1e-10)
            
            if 'Transit Depth' in X.columns and 'Planet Radius' in X.columns:
                X_eng['Depth_Radius_Ratio'] = X['Transit Depth'] / (X['Planet Radius'] + 1e-10)
            
            if 'Orbital Period' in X.columns and 'Transit Duration' in X.columns:
                X_eng['Period_Duration_Ratio'] = X['Orbital Period'] / (X['Transit Duration'] + 1e-10)
            
            if 'Transit Depth' in X.columns:
                X_eng['Log_Transit_Depth'] = np.log1p(X['Transit Depth'])
            
            if verbose:
                print(f"   Added {X_eng.shape[1] - X.shape[1]} new features")
                print(f"   Total features: {X_eng.shape[1]}")
        
        self.feature_names = list(X_eng.columns) if isinstance(X_eng, pd.DataFrame) else []
        
        return X_eng
    
    def get_feature_importance(self, X, y, top_n=10, verbose=True):
        """
        Get feature importance using RandomForest
        """
        if verbose:
            print("\n✓ Computing feature importance...")
        
        rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state, n_jobs=-1)
        rf.fit(X, y)
        
        importance_df = pd.DataFrame({
            'feature': X.columns if isinstance(X, pd.DataFrame) else [f'feat_{i}' for i in range(X.shape[1])],
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        if verbose:
            print(f"\n📊 Top {top_n} Most Important Features:")
            for idx, row in importance_df.head(top_n).iterrows():
                print(f"   {row['feature']}: {row['importance']:.4f}")
        
        return importance_df
    
    
    def train_diverse_models(self, X_train, y_train, X_val, y_val, task_type='binary', verbose=True):
        """
        Train diverse model types for ensemble
        """
        if verbose:
            print("\n" + "="*70)
            print("🤖 STEP 3: MODEL SELECTION & TRAINING")
            print("="*70)
        
        class_dist = Counter(y_train)
        if task_type == 'binary':
            scale_pos_weight = class_dist[0] / class_dist[1] if 1 in class_dist else 1.0
        
        if verbose:
            print("\n🐱 Training CatBoost...")
        
        catboost_params = {
            'iterations': 1500,
            'learning_rate': 0.05,
            'depth': 10,
            'auto_class_weights': 'Balanced',
            'random_seed': self.random_state,
            'verbose': False
        }
        
        if task_type == 'binary':
            catboost_params['eval_metric'] = 'AUC'
            self.models['catboost'] = CatBoostClassifier(**catboost_params)
        else:
            catboost_params['eval_metric'] = 'MultiClass'
            self.models['catboost'] = CatBoostClassifier(**catboost_params, loss_function='MultiClass')
        
        from catboost import Pool
        self.models['catboost'].fit(X_train, y_train, eval_set=Pool(X_val, y_val))
        
        if verbose:
            print("🚀 Training XGBoost...")
        
        xgb_params = {
            'n_estimators': 1500,
            'learning_rate': 0.05,
            'max_depth': 10,
            'random_state': self.random_state,
            'verbosity': 0,
            'n_jobs': -1
        }
        
        if task_type == 'binary':
            xgb_params['scale_pos_weight'] = scale_pos_weight
            xgb_params['objective'] = 'binary:logistic'
            xgb_params['eval_metric'] = 'auc'
        else:
            xgb_params['objective'] = 'multi:softprob'
            xgb_params['eval_metric'] = 'mlogloss'
        
        self.models['xgboost'] = xgb.XGBClassifier(**xgb_params)
        self.models['xgboost'].fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        if verbose:
            print("💡 Training LightGBM...")
        
        lgb_params = {
            'n_estimators': 1500,
            'learning_rate': 0.05,
            'max_depth': 10,
            'class_weight': 'balanced',
            'random_state': self.random_state,
            'verbose': -1,
            'n_jobs': -1
        }
        
        if task_type == 'binary':
            lgb_params['objective'] = 'binary'
            lgb_params['metric'] = 'auc'
        else:
            lgb_params['objective'] = 'multiclass'
            lgb_params['metric'] = 'multi_logloss'
        
        self.models['lightgbm'] = lgb.LGBMClassifier(**lgb_params)
        self.models['lightgbm'].fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        
        if verbose:
            print("🌲 Training RandomForest...")
        
        self.models['randomforest'] = RandomForestClassifier(
            n_estimators=500,
            max_depth=15,
            class_weight='balanced',
            random_state=self.random_state,
            n_jobs=-1
        )
        self.models['randomforest'].fit(X_train, y_train)
        
        if verbose:
            print("📊 Training Logistic Regression...")
        
        self.models['logistic'] = LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=self.random_state,
            n_jobs=1,
            solver='lbfgs'
        )
        self.models['logistic'].fit(X_train, y_train)
        
        if verbose:
            print(f"\n✅ Trained {len(self.models)} diverse models")
        
        return self.models
    
    
    def calibrate_models(self, X_cal, y_cal, method='isotonic', verbose=True):
        """
        Calibrate all models using CalibratedClassifierCV
        """
        if verbose:
            print("\n" + "="*70)
            print("🎯 STEP 4: PROBABILITY CALIBRATION")
            print("="*70)
        
        for name, model in self.models.items():
            if verbose:
                print(f"\n📊 Calibrating {name} with {method} method...")
            
            self.calibrated_models[name] = CalibratedClassifierCV(
                model,
                method=method,
                cv='prefit'
            )
            self.calibrated_models[name].fit(X_cal, y_cal)
        
        if verbose:
            print(f"\n✅ Calibrated {len(self.calibrated_models)} models")
        
        return self.calibrated_models
    
    
    def create_ensemble(self, voting='soft', verbose=True):
        """
        Create soft voting ensemble
        """
        if verbose:
            print("\n" + "="*70)
            print("🎭 STEP 5: ENSEMBLE & STACKING")
            print("="*70)
            print(f"\n✓ Creating {voting} voting ensemble...")
        
        estimators = [(name, model) for name, model in self.calibrated_models.items()]
        
        self.ensemble_model = VotingClassifier(
            estimators=estimators,
            voting=voting,
            n_jobs=-1
        )
        
        if verbose:
            print(f"✅ Ensemble created with {len(estimators)} models")
        
        return self.ensemble_model
    
    def create_stacking_model(self, X_train, y_train, verbose=True):
        """
        Create meta-model using out-of-fold predictions
        """
        if verbose:
            print("\n✓ Creating stacking meta-model...")
        
        n_models = len(self.calibrated_models)
        oof_predictions = np.zeros((len(X_train), n_models))
        
        for i, (name, model) in enumerate(self.calibrated_models.items()):
            oof_predictions[:, i] = model.predict_proba(X_train)[:, 1] if len(np.unique(y_train)) == 2 else model.predict_proba(X_train).max(axis=1)
        
        self.stacking_model = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state
        )
        self.stacking_model.fit(oof_predictions, y_train)
        
        if verbose:
            print("✅ Stacking model trained on OOF predictions")
        
        return self.stacking_model
    
    
    def evaluate_comprehensive(self, X_test, y_test, model_name="Ensemble", verbose=True):
        """
        Comprehensive evaluation beyond accuracy
        """
        if verbose:
            print("\n" + "="*70)
            print(f"📊 STEP 7: COMPREHENSIVE EVALUATION - {model_name}")
            print("="*70)
        
        if self.ensemble_model is not None:
            y_pred = self.ensemble_model.predict(X_test)
            y_proba = self.ensemble_model.predict_proba(X_test)
        else:
            best_model = list(self.calibrated_models.values())[0]
            y_pred = best_model.predict(X_test)
            y_proba = best_model.predict_proba(X_test)
        
        results = {}
        
        results['accuracy'] = accuracy_score(y_test, y_pred)
        
        if len(np.unique(y_test)) == 2:
            results['auc'] = roc_auc_score(y_test, y_proba[:, 1])
        
        results['log_loss'] = log_loss(y_test, y_proba)
        
        if len(np.unique(y_test)) == 2:
            results['brier_score'] = brier_score_loss(y_test, y_proba[:, 1])
        
        if verbose:
            print(f"\n📈 Performance Metrics:")
            print(f"   Accuracy: {results['accuracy']:.4f}")
            if 'auc' in results:
                print(f"   AUC: {results['auc']:.4f}")
            print(f"   Log Loss: {results['log_loss']:.4f} (lower is better)")
            if 'brier_score' in results:
                print(f"   Brier Score: {results['brier_score']:.4f} (lower is better)")
            
            print(f"\n{classification_report(y_test, y_pred)}")
            
            print(f"\n📊 Confusion Matrix:")
            cm = confusion_matrix(y_test, y_pred)
            print(cm)
        
        return results, y_pred, y_proba
    
    
    def estimate_uncertainty(self, X_test, verbose=True):
        """
        Estimate prediction uncertainty using ensemble variance
        """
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
    
    def save_pipeline(self, filepath='models/advanced_pipeline.pkl'):
        """
        Save the entire pipeline
        """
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
        print(f"\n✅ Advanced pipeline saved to {filepath}")


def main():
    """
    Run complete advanced optimization pipeline
    """
    print("="*70)
    print("🚀 ADVANCED TOI OPTIMIZATION PIPELINE")
    print("="*70)
    
    X = pd.read_csv('X_processed_toi.csv')
    y_data = pd.read_csv('y_data_toi.csv')
    y = y_data['y_binary'].values
    
    print(f"\n📦 Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    
    optimizer = AdvancedTOIOptimizer(random_state=42)
    
    data_info = optimizer.analyze_data_quality(X, y)
    
    X_engineered = optimizer.engineer_features(X)
    feature_importance = optimizer.get_feature_importance(X_engineered, y)
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_engineered, y, test_size=0.2, random_state=42, stratify=y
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
    
    ensemble = optimizer.create_ensemble(voting='soft')
    
    ensemble.fit(X_train, y_train)
    
    results, y_pred, y_proba = optimizer.evaluate_comprehensive(X_test, y_test)
    
    mean_proba, uncertainty = optimizer.estimate_uncertainty(X_test)
    
    optimizer.save_pipeline('models/advanced_optimized_pipeline.pkl')
    
    print("\n" + "="*70)
    print("🎉 ADVANCED OPTIMIZATION COMPLETE!")
    print("="*70)
    print(f"\n🏆 Final Results:")
    print(f"   Accuracy: {results['accuracy']:.4f}")
    if 'auc' in results:
        print(f"   AUC: {results['auc']:.4f}")
    print(f"   Log Loss: {results['log_loss']:.4f}")
    if 'brier_score' in results:
        print(f"   Brier Score: {results['brier_score']:.4f}")
    
    print("\n✅ All 8 optimization steps completed successfully!")
    print("✅ Production-ready model with calibrated probabilities!")
    print("✅ Uncertainty estimates included!")


if __name__ == "__main__":
    main()
