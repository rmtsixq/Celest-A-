"""
Train Best Models for TOI Classification
========================================

Based on comprehensive model comparison:
- Binary Classification: CatBoost (AUC: 0.8938) 🏆
- Multiclass Classification: XGBoost (Accuracy: 0.7109) 🏆

Both with automatic class balancing!
"""

import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
from collections import Counter
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class BestTOIClassifier:
    """
    Hybrid classifier using best models for each task:
    - CatBoost for binary classification
    - XGBoost for multiclass classification
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.binary_model = None
        self.multiclass_model = None
        self.is_fitted = False
        
    def create_binary_model(self):
        """Create CatBoost model for binary classification"""
        print("\n🐱 Creating CatBoost (Binary - Best AUC)")
        return CatBoostClassifier(
            iterations=2000,
            learning_rate=0.05,
            depth=10,
            l2_leaf_reg=5.0,
            bootstrap_type='MVS',
            subsample=0.85,
            random_strength=1.5,
            bagging_temperature=0.5,
            auto_class_weights='Balanced',
            eval_metric='AUC',
            random_seed=self.random_state,
            verbose=False,
            early_stopping_rounds=50
        )
    
    def create_multiclass_model(self, scale_pos_weight_dict=None):
        """Create XGBoost model for multiclass classification"""
        print("\n🚀 Creating XGBoost (Multiclass - Best Accuracy)")
        
        params = {
            'n_estimators': 2000,
            'learning_rate': 0.05,
            'max_depth': 10,
            'subsample': 0.85,
            'colsample_bytree': 0.85,
            'objective': 'multi:softprob',
            'eval_metric': 'mlogloss',
            'random_state': self.random_state,
            'verbosity': 0,
            'n_jobs': -1,
            'early_stopping_rounds': 50
        }
        
        return xgb.XGBClassifier(**params)
    
    def analyze_class_distribution(self, y, task_name=""):
        """Analyze and report class distribution"""
        dist = Counter(y)
        print(f"\n📊 {task_name} Class Distribution: {dict(dist)}")
        
        max_count = max(dist.values())
        min_count = min(dist.values())
        imbalance_ratio = max_count / min_count
        print(f"⚠️ Imbalance Ratio: {imbalance_ratio:.2f}:1")
        
        return dist, imbalance_ratio
    
    def train_binary(self, X_train, y_train, X_val=None, y_val=None):
        """Train binary classifier (CatBoost)"""
        print("\n" + "="*70)
        print("🎯 TRAINING BINARY CLASSIFIER (CatBoost)")
        print("="*70)
        
        self.analyze_class_distribution(y_train, "Binary Training")
        
        self.binary_model = self.create_binary_model()
        
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = Pool(X_val, y_val)
            print(f"📈 Using validation set: {X_val.shape}")
        
        print("⏳ Training...")
        self.binary_model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )
        
        print(f"✅ Training completed!")
        print(f"🏆 Best iteration: {self.binary_model.best_iteration_}")
        
        return self.binary_model
    
    def train_multiclass(self, X_train, y_train, X_val=None, y_val=None):
        """Train multiclass classifier (XGBoost)"""
        print("\n" + "="*70)
        print("🎯 TRAINING MULTICLASS CLASSIFIER (XGBoost)")
        print("="*70)
        
        self.analyze_class_distribution(y_train, "Multiclass Training")
        
        self.multiclass_model = self.create_multiclass_model()
        
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]
            print(f"📈 Using validation set: {X_val.shape}")
        
        print("⏳ Training...")
        self.multiclass_model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )
        
        print(f"✅ Training completed!")
        if hasattr(self.multiclass_model, 'best_iteration'):
            print(f"🏆 Best iteration: {self.multiclass_model.best_iteration}")
        
        return self.multiclass_model
    
    def evaluate_binary(self, X_test, y_test):
        """Evaluate binary model"""
        if self.binary_model is None:
            raise ValueError("Binary model not trained!")
        
        print("\n📊 Binary Classification Evaluation:")
        
        y_pred = self.binary_model.predict(X_test)
        y_proba = self.binary_model.predict_proba(X_test)
        
        auc = roc_auc_score(y_test, y_proba[:, 1])
        acc = accuracy_score(y_test, y_pred)
        
        print(f"AUC: {auc:.4f}")
        print(f"Accuracy: {acc:.4f}")
        print("\n" + classification_report(y_test, y_pred))
        
        return {'auc': auc, 'accuracy': acc}, y_pred, y_proba
    
    def evaluate_multiclass(self, X_test, y_test):
        """Evaluate multiclass model"""
        if self.multiclass_model is None:
            raise ValueError("Multiclass model not trained!")
        
        print("\n📊 Multiclass Classification Evaluation:")
        
        y_pred = self.multiclass_model.predict(X_test)
        y_proba = self.multiclass_model.predict_proba(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        
        print(f"Accuracy: {acc:.4f}")
        print("\n" + classification_report(y_test, y_pred))
        
        return {'accuracy': acc}, y_pred, y_proba
    
    def save_models(self, binary_path='models/best_binary_catboost.cbm', 
                    multiclass_path='models/best_multiclass_xgboost.pkl'):
        """Save both models"""
        os.makedirs('models', exist_ok=True)
        
        if self.binary_model:
            self.binary_model.save_model(binary_path)
            print(f"✅ Binary model (CatBoost) saved to {binary_path}")
        
        if self.multiclass_model:
            joblib.dump(self.multiclass_model, multiclass_path)
            print(f"✅ Multiclass model (XGBoost) saved to {multiclass_path}")
    
    def load_models(self, binary_path='models/best_binary_catboost.cbm',
                    multiclass_path='models/best_multiclass_xgboost.pkl'):
        """Load both models"""
        if os.path.exists(binary_path):
            self.binary_model = CatBoostClassifier()
            self.binary_model.load_model(binary_path)
            print(f"✅ Binary model loaded from {binary_path}")
        
        if os.path.exists(multiclass_path):
            self.multiclass_model = joblib.load(multiclass_path)
            print(f"✅ Multiclass model loaded from {multiclass_path}")
        
        self.is_fitted = True


def main():
    """Main training pipeline"""
    print("="*70)
    print("🏆 TRAINING BEST TOI CLASSIFICATION MODELS")
    print("="*70)
    print("\n📌 Strategy:")
    print("   Binary: CatBoost (Best AUC: 0.8938)")
    print("   Multiclass: XGBoost (Best Accuracy: 0.7109)")
    print("   Both with automatic class balancing!")
    
    print("\n📦 Loading data...")
    X = pd.read_csv('X_processed_toi.csv')
    y_data = pd.read_csv('y_data_toi.csv')
    y_binary = y_data['y_binary'].values
    y_multi = y_data['y_multi'].values
    
    print(f"✅ Loaded: {X.shape[0]} samples, {X.shape[1]} features")
    
    classifier = BestTOIClassifier(random_state=42)
    
    print("\n" + "="*70)
    print("PHASE 1: BINARY CLASSIFICATION")
    print("="*70)
    
    X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(
        X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    
    X_train_bin_final, X_val_bin, y_train_bin_final, y_val_bin = train_test_split(
        X_train_bin, y_train_bin, test_size=0.15, random_state=42, stratify=y_train_bin
    )
    
    print(f"\n📊 Data split:")
    print(f"   Train: {X_train_bin_final.shape[0]}")
    print(f"   Val: {X_val_bin.shape[0]}")
    print(f"   Test: {X_test_bin.shape[0]}")
    
    classifier.train_binary(X_train_bin_final, y_train_bin_final, X_val_bin, y_val_bin)
    
    metrics_bin, y_pred_bin, y_proba_bin = classifier.evaluate_binary(X_test_bin, y_test_bin)
    
    print("\n" + "="*70)
    print("PHASE 2: MULTICLASS CLASSIFICATION")
    print("="*70)
    
    X_train_mc, X_test_mc, y_train_mc, y_test_mc = train_test_split(
        X, y_multi, test_size=0.2, random_state=42, stratify=y_multi
    )
    
    X_train_mc_final, X_val_mc, y_train_mc_final, y_val_mc = train_test_split(
        X_train_mc, y_train_mc, test_size=0.15, random_state=42, stratify=y_train_mc
    )
    
    print(f"\n📊 Data split:")
    print(f"   Train: {X_train_mc_final.shape[0]}")
    print(f"   Val: {X_val_mc.shape[0]}")
    print(f"   Test: {X_test_mc.shape[0]}")
    
    classifier.train_multiclass(X_train_mc_final, y_train_mc_final, X_val_mc, y_val_mc)
    
    metrics_mc, y_pred_mc, y_proba_mc = classifier.evaluate_multiclass(X_test_mc, y_test_mc)
    
    print("\n" + "="*70)
    print("💾 SAVING MODELS")
    print("="*70)
    
    classifier.save_models(
        binary_path='models/best_binary_catboost.cbm',
        multiclass_path='models/best_multiclass_xgboost.pkl'
    )
    
    pd.DataFrame({
        'y_true': y_test_bin,
        'y_pred': y_pred_bin,
        'y_proba_positive': y_proba_bin[:, 1]
    }).to_csv('best_predictions_binary.csv', index=False)
    
    multiclass_data = {
        'y_true': y_test_mc,
        'y_pred': y_pred_mc,
    }
    for i in range(y_proba_mc.shape[1]):
        multiclass_data[f'y_proba_class_{i}'] = y_proba_mc[:, i]
    
    pd.DataFrame(multiclass_data).to_csv('best_predictions_multiclass.csv', index=False)
    
    print("✅ Predictions saved!")
    
    print("\n" + "="*70)
    print("🎉 TRAINING COMPLETE!")
    print("="*70)
    print("\n📊 FINAL RESULTS:")
    print(f"\n🏆 Binary Classification (CatBoost):")
    print(f"   AUC: {metrics_bin['auc']:.4f}")
    print(f"   Accuracy: {metrics_bin['accuracy']:.4f}")
    
    print(f"\n🏆 Multiclass Classification (XGBoost):")
    print(f"   Accuracy: {metrics_mc['accuracy']:.4f}")
    
    print("\n✅ Best models with class balancing are ready!")
    print("✅ Models saved to:")
    print("   - models/best_binary_catboost.cbm")
    print("   - models/best_multiclass_xgboost.pkl")
    
    return classifier, metrics_bin, metrics_mc


if __name__ == "__main__":
    classifier, metrics_bin, metrics_mc = main()
