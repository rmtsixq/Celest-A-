"""
CatBoost Model for TOI Classification
===================================

Optimized CatBoost model for classifying TESS Objects of Interest (TOI).
Handles both binary classification (Planet vs False Positive) and multi-class
classification (Confirmed Planet, Planet Candidate, False Positive).
"""

import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class TOICatBoostModel:
    """
    CatBoost classifier optimized for TOI dataset
    """
    
    def __init__(self, task_type='binary', random_state=42):
        self.random_state = random_state
        self.task_type = task_type
        
        if task_type == 'binary':
            self.params = {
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
                'task_type': 'CPU',
                'verbose': 100,
                'random_seed': random_state,
                'thread_count': -1,
                'early_stopping_rounds': 50,
                'use_best_model': True
            }
        else:
            self.params = {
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
                'eval_metric': 'MultiClass',
                'task_type': 'CPU',
                'verbose': 100,
                'random_seed': random_state,
                'thread_count': -1,
                'early_stopping_rounds': 50,
                'use_best_model': True
            }
        
        self.model = None
        self.feature_importance = None
        self.is_fitted = False
        
    def adjust_class_weights(self, y):
        """Calculate and adjust class weights for imbalanced dataset"""
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(y)
        class_weights = compute_class_weight('balanced', classes=classes, y=y)
        
        if self.task_type == 'binary':
            pos_weight = class_weights[1] / class_weights[0] if len(class_weights) == 2 else 1.0
            self.params['scale_pos_weight'] = pos_weight
            print(f"Adjusted scale_pos_weight to: {pos_weight:.3f}")
        else:
            class_weight_dict = {i: w for i, w in enumerate(class_weights)}
            self.params['class_weights'] = list(class_weights)
            print(f"Using class weights: {class_weight_dict}")
    
    def fit(self, X, y, X_val=None, y_val=None, verbose=True):
        """Train the CatBoost model"""
        if verbose:
            print(f"Training CatBoost model ({self.task_type})...")
            print(f"Training set shape: {X.shape}")
            print(f"Class distribution: {pd.Series(y).value_counts().to_dict()}")
        
        if 'auto_class_weights' not in self.params:
            self.adjust_class_weights(y)
        
        if self.task_type == 'binary':
            self.model = CatBoostClassifier(**self.params)
        else:
            self.model = CatBoostClassifier(**self.params, loss_function='MultiClass')
        
        eval_set = None
        early_stop = None
        if X_val is not None and y_val is not None:
            eval_set = Pool(X_val, y_val)
            early_stop = self.params.get('early_stopping_rounds', 50)
        
        self.model.fit(
            X, y,
            eval_set=eval_set,
            early_stopping_rounds=early_stop,
            verbose=100 if verbose else False,
            plot=False
        )
        
        self.feature_importance = pd.DataFrame({
            'feature': X.columns if hasattr(X, 'columns') else [f'feature_{i}' for i in range(X.shape[1])],
            'importance': self.model.get_feature_importance()
        }).sort_values('importance', ascending=False)
        
        self.is_fitted = True
        
        if verbose:
            print("Training completed!")
            print(f"Best iteration: {self.model.best_iteration_}")
        
        return self
    
    def predict(self, X):
        """Make predictions"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first!")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first!")
        return self.model.predict_proba(X)
    
    def evaluate(self, X, y, verbose=True):
        """Evaluate model performance"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first!")
        
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)
        
        if self.task_type == 'binary':
            auc_score = roc_auc_score(y, y_proba[:, 1])
            metrics = {
                'AUC': auc_score,
                'accuracy': (y_pred == y).mean()
            }
        else:
            from sklearn.metrics import accuracy_score
            metrics = {
                'accuracy': accuracy_score(y, y_pred)
            }
        
        if verbose:
            print(f"\nModel Evaluation ({self.task_type}):")
            for metric, value in metrics.items():
                print(f"{metric}: {value:.4f}")
            
            print(f"\nClassification Report:")
            print(classification_report(y, y_pred))
        
        return metrics, y_pred, y_proba
    
    def cross_validate(self, X, y, cv=5, verbose=True):
        """Perform cross-validation"""
        if verbose:
            print(f"Performing {cv}-fold cross-validation...")
        
        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        cv_params = self.params.copy()
        cv_params.pop('early_stopping_rounds', None)
        cv_params.pop('use_best_model', None)
        cv_params['iterations'] = 500
        cv_params['verbose'] = False
        
        if self.task_type == 'binary':
            temp_model = CatBoostClassifier(**cv_params)
            scoring = 'roc_auc'
        else:
            temp_model = CatBoostClassifier(**cv_params, loss_function='MultiClass')
            scoring = 'accuracy'
        
        cv_scores = cross_val_score(temp_model, X, y, cv=cv_splitter, scoring=scoring)
        
        if verbose:
            print(f"CV Scores: {cv_scores}")
            print(f"Mean CV Score: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        return cv_scores
    
    def plot_feature_importance(self, top_n=20, figsize=(12, 8)):
        """Plot feature importance"""
        if self.feature_importance is None:
            raise ValueError("Model must be fitted first!")
        
        plt.figure(figsize=figsize)
        top_features = self.feature_importance.head(top_n)
        
        sns.barplot(data=top_features, y='feature', x='importance', palette='viridis')
        plt.title(f'Top {top_n} Feature Importance - CatBoost TOI Model')
        plt.xlabel('Feature Importance')
        plt.ylabel('Features')
        plt.tight_layout()
        
        return plt.gcf()
    
    def get_prediction_explanation(self, X_sample, feature_names=None):
        """Get SHAP-style feature contributions for a single prediction"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first!")
        
        contributions = self.model.get_feature_importance(
            Pool(X_sample.reshape(1, -1)), 
            type='ShapValues'
        )
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(X_sample))]
        
        explanation = pd.DataFrame({
            'feature': feature_names,
            'contribution': contributions[0][:-1]
        }).sort_values('contribution', key=abs, ascending=False)
        
        return explanation
    
    def save_model(self, filepath='models/catboost_toi_model.cbm'):
        """Save the trained model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first!")
        
        self.model.save_model(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='models/catboost_toi_model.cbm'):
        """Load a trained model"""
        self.model = CatBoostClassifier()
        self.model.load_model(filepath)
        self.is_fitted = True
        print(f"Model loaded from {filepath}")

def main():
    """Train and evaluate CatBoost model on TOI dataset"""
    print("=" * 50)
    print("CatBoost TOI Classification Model")
    print("=" * 50)
    
    try:
        X = pd.read_csv('X_processed_toi.csv')
        y_data = pd.read_csv('y_data_toi.csv')
        y_binary = y_data['y_binary'].values
        y_multi = y_data['y_multi'].values
        
        print(f"Loaded data: {X.shape[0]} samples, {X.shape[1]} features")
    except FileNotFoundError:
        print("Preprocessed data not found. Running preprocessing first...")
        from toi_data_preprocessing import main as preprocess_main
        X, y_binary, y_multi, _ = preprocess_main()
    
    print("\n" + "=" * 30)
    print("BINARY CLASSIFICATION")
    print("=" * 30)
    
    binary_model = TOICatBoostModel(task_type='binary')
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train_bin, y_test_bin = train_test_split(
        X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    
    X_train_bin, X_val_bin, y_train_bin_final, y_val_bin = train_test_split(
        X_train, y_train_bin, test_size=0.15, random_state=42, stratify=y_train_bin
    )
    
    cv_scores = binary_model.cross_validate(X_train, y_train_bin)
    
    print(f"Training with validation set for early stopping...")
    print(f"Train size: {X_train_bin.shape[0]}, Val size: {X_val_bin.shape[0]}, Test size: {X_test.shape[0]}")
    binary_model.fit(X_train_bin, y_train_bin_final, X_val=X_val_bin, y_val=y_val_bin, verbose=True)
    
    train_metrics, _, _ = binary_model.evaluate(X_train, y_train_bin)
    test_metrics, y_pred_bin, y_proba_bin = binary_model.evaluate(X_test, y_test_bin)
    
    fig = binary_model.plot_feature_importance()
    fig.savefig('toi_feature_importance_binary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\n" + "=" * 30)
    print("MULTICLASS CLASSIFICATION")
    print("=" * 30)
    
    multiclass_model = TOICatBoostModel(task_type='multiclass')
    
    X_train_mc, X_test_mc, y_train_mc, y_test_mc = train_test_split(
        X, y_multi, test_size=0.2, random_state=42, stratify=y_multi
    )
    
    X_train_mc_final, X_val_mc, y_train_mc_final, y_val_mc = train_test_split(
        X_train_mc, y_train_mc, test_size=0.15, random_state=42, stratify=y_train_mc
    )
    
    cv_scores_mc = multiclass_model.cross_validate(X_train_mc, y_train_mc)
    
    print(f"Training with validation set for early stopping...")
    print(f"Train size: {X_train_mc_final.shape[0]}, Val size: {X_val_mc.shape[0]}, Test size: {X_test_mc.shape[0]}")
    multiclass_model.fit(X_train_mc_final, y_train_mc_final, X_val=X_val_mc, y_val=y_val_mc, verbose=True)
    
    train_metrics_mc, _, _ = multiclass_model.evaluate(X_train_mc, y_train_mc)
    test_metrics_mc, y_pred_mc, y_proba_mc = multiclass_model.evaluate(X_test_mc, y_test_mc)
    
    fig = multiclass_model.plot_feature_importance()
    fig.savefig('toi_feature_importance_multiclass.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    import os
    os.makedirs('models', exist_ok=True)
    binary_model.save_model('models/catboost_toi_binary.cbm')
    multiclass_model.save_model('models/catboost_toi_multiclass.cbm')
    
    pd.DataFrame({
        'y_true_binary': y_test_bin,
        'y_pred_binary': y_pred_bin,
        'y_proba_positive': y_proba_bin[:, 1]
    }).to_csv('catboost_toi_predictions_binary.csv', index=False)
    
    multiclass_data = {
        'y_true_multiclass': y_test_mc.flatten() if hasattr(y_test_mc, 'flatten') else y_test_mc,
        'y_pred_multiclass': y_pred_mc.flatten() if hasattr(y_pred_mc, 'flatten') else y_pred_mc,
    }
    
    for i in range(y_proba_mc.shape[1]):
        multiclass_data[f'y_proba_class_{i}'] = y_proba_mc[:, i].flatten()
    
    pd.DataFrame(multiclass_data).to_csv('catboost_toi_predictions_multiclass.csv', index=False)
    
    print(f"\n" + "=" * 50)
    print("TRAINING SUMMARY")
    print("=" * 50)
    print(f"Binary Classification AUC: {test_metrics['AUC']:.4f}")
    print(f"Multiclass Classification Accuracy: {test_metrics_mc['accuracy']:.4f}")
    print(f"Models and predictions saved!")
    
    return binary_model, multiclass_model

if __name__ == "__main__":
    binary_model, multiclass_model = main()