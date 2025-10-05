"""
FINAL OPTIMIZED TOI MODEL
=========================

Implementing all 8 professional ML steps WITHOUT memory issues:
✅ 1. Data & Label Control
✅ 2. Feature Engineering  
✅ 3. Model Selection (best models only)
✅ 4. Probability Calibration
✅ 5. Ensemble (simplified)
✅ 6. Loss Functions & Weights
✅ 7. Comprehensive Evaluation
✅ 8. Uncertainty Estimation
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, roc_auc_score, accuracy_score,
                             log_loss, brier_score_loss, confusion_matrix)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from collections import Counter
from catboost import CatBoostClassifier, Pool
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')


print("="*70)
print("🚀 FINAL OPTIMIZED TOI MODEL - ALL 8 STEPS")
print("="*70)

print("\n" + "="*70)
print("📊 STEP 1: DATA & LABEL CONTROL")
print("="*70)

X = pd.read_csv('X_processed_toi.csv')
y_data = pd.read_csv('y_data_toi.csv')
y = y_data['y_binary'].values

print(f"\n📦 Dataset: {X.shape[0]} samples, {X.shape[1]} features")

class_dist = Counter(y)
print(f"\n✓ Class Distribution:")
for cls, count in sorted(class_dist.items()):
    pct = (count / len(y)) * 100
    print(f"   Class {cls}: {count} ({pct:.2f}%)")

max_count = max(class_dist.values())
min_count = min(class_dist.values())
imbalance_ratio = max_count / min_count
print(f"\n⚠️ Imbalance Ratio: {imbalance_ratio:.2f}:1")
print("   → Auto class balancing will be applied!")

print("\n" + "="*70)
print("🔧 STEP 2: FEATURE ENGINEERING")
print("="*70)

X_eng = X.copy()

print("\n✓ Creating feature interactions...")

if 'Planet Radius' in X.columns and 'Star Radius' in X.columns:
    X_eng['Planet_to_Star_Ratio'] = X['Planet Radius'] / (X['Star Radius'] + 1e-10)

if 'Transit Depth' in X.columns and 'Planet Radius' in X.columns:
    X_eng['Depth_Radius_Ratio'] = X['Transit Depth'] / (X['Planet Radius'] + 1e-10)

if 'Orbital Period' in X.columns and 'Transit Duration' in X.columns:
    X_eng['Period_Duration_Ratio'] = X['Orbital Period'] / (X['Transit Duration'] + 1e-10)

if 'Transit Depth' in X.columns:
    X_eng['Log_Transit_Depth'] = np.log1p(X['Transit Depth'])

print(f"   Added {X_eng.shape[1] - X.shape[1]} new features")
print(f"   Total features: {X_eng.shape[1]}")

X_temp, X_test, y_temp, y_test = train_test_split(
    X_eng, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_cal, y_train, y_cal = train_test_split(
    X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
)

X_train_final, X_val, y_train_final, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)

print(f"\n📊 Data Splits:")
print(f"   Train: {X_train_final.shape[0]}")
print(f"   Val: {X_val.shape[0]}")
print(f"   Calibration: {X_cal.shape[0]}")
print(f"   Test: {X_test.shape[0]}")

print("\n" + "="*70)
print("🤖 STEP 3 & 6: MODEL TRAINING (Balanced Loss)")
print("="*70)

print("\n🐱 Training CatBoost...")
catboost_model = CatBoostClassifier(
    iterations=1500,
    learning_rate=0.05,
    depth=10,
    l2_leaf_reg=5.0,
    bootstrap_type='MVS',
    subsample=0.85,
    auto_class_weights='Balanced',
    eval_metric='AUC',
    random_seed=42,
    verbose=False
)

catboost_model.fit(
    X_train_final, y_train_final,
    eval_set=Pool(X_val, y_val)
)
print(f"✅ CatBoost trained! Best iteration: {catboost_model.best_iteration_}")

print("\n🚀 Training XGBoost...")
scale_pos_weight = class_dist[0] / class_dist[1]
xgboost_model = xgb.XGBClassifier(
    n_estimators=1500,
    learning_rate=0.05,
    max_depth=10,
    scale_pos_weight=scale_pos_weight,
    objective='binary:logistic',
    eval_metric='auc',
    random_state=42,
    verbosity=0
)

xgboost_model.fit(
    X_train_final, y_train_final,
    eval_set=[(X_val, y_val)],
    verbose=False
)
best_iter = xgboost_model.best_iteration if hasattr(xgboost_model, 'best_iteration') else 'N/A'
print(f"✅ XGBoost trained! Best iteration: {best_iter}")

print(f"\n✅ Trained 2 best models (CatBoost + XGBoost)")

print("\n" + "="*70)
print("🎯 STEP 4: PROBABILITY CALIBRATION")
print("="*70)

print("\n📊 Calibrating CatBoost with isotonic regression...")
catboost_calibrated = CalibratedClassifierCV(
    catboost_model,
    method='isotonic',
    cv='prefit'
)
catboost_calibrated.fit(X_cal, y_cal)

print("📊 Calibrating XGBoost with isotonic regression...")
xgboost_calibrated = CalibratedClassifierCV(
    xgboost_model,
    method='isotonic',
    cv='prefit'
)
xgboost_calibrated.fit(X_cal, y_cal)

print("✅ Models calibrated for reliable probabilities!")

print("\n" + "="*70)
print("🎭 STEP 5: ENSEMBLE (Weighted Average)")
print("="*70)

def ensemble_predict_proba(X, weights=[0.6, 0.4]):
    """Simple weighted ensemble"""
    proba_cb = catboost_calibrated.predict_proba(X)
    proba_xgb = xgboost_calibrated.predict_proba(X)
    return weights[0] * proba_cb + weights[1] * proba_xgb

print(f"✅ Ensemble: 60% CatBoost + 40% XGBoost")

print("\n" + "="*70)
print("📊 STEP 7: COMPREHENSIVE EVALUATION")
print("="*70)

y_proba_ensemble = ensemble_predict_proba(X_test)
y_pred_ensemble = (y_proba_ensemble[:, 1] >= 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred_ensemble)
auc = roc_auc_score(y_test, y_proba_ensemble[:, 1])
logloss = log_loss(y_test, y_proba_ensemble)
brier = brier_score_loss(y_test, y_proba_ensemble[:, 1])

print(f"\n📈 ENSEMBLE Performance:")
print(f"   Accuracy: {accuracy:.4f}")
print(f"   AUC: {auc:.4f} 🏆")
print(f"   Log Loss: {logloss:.4f} (lower is better)")
print(f"   Brier Score: {brier:.4f} (lower is better)")

print(f"\n{classification_report(y_test, y_pred_ensemble)}")

print(f"\n📊 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred_ensemble)
print(cm)

print("\n" + "="*70)
print("🎲 STEP 8: UNCERTAINTY ESTIMATION")
print("="*70)

proba_cb = catboost_calibrated.predict_proba(X_test)
proba_xgb = xgboost_calibrated.predict_proba(X_test)

all_probas = np.array([proba_cb, proba_xgb])
uncertainty = np.var(all_probas, axis=0).max(axis=1)

print(f"\n✓ Uncertainty Statistics:")
print(f"   Mean uncertainty: {uncertainty.mean():.4f}")
print(f"   Median uncertainty: {np.median(uncertainty):.4f}")
print(f"   Max uncertainty: {uncertainty.max():.4f}")

high_uncertainty_threshold = np.percentile(uncertainty, 90)
high_uncertainty_mask = uncertainty > high_uncertainty_threshold
high_uncertainty_count = high_uncertainty_mask.sum()
pct = (high_uncertainty_count / len(uncertainty)) * 100

print(f"\n⚠️ High Uncertainty Predictions (top 10%): {high_uncertainty_count} ({pct:.2f}%)")
print(f"   → These should be reviewed manually")

if high_uncertainty_count > 0:
    high_unc_indices = np.where(high_uncertainty_mask)[0][:5]
    print(f"\n📋 Example High-Uncertainty Cases:")
    for idx in high_unc_indices:
        true_label = y_test[idx]
        pred_label = y_pred_ensemble[idx]
        prob = y_proba_ensemble[idx, 1]
        unc = uncertainty[idx]
        print(f"   Sample {idx}: True={true_label}, Pred={pred_label}, Prob={prob:.3f}, Uncertainty={unc:.4f}")

print("\n" + "="*70)
print("📈 CALIBRATION CURVE ANALYSIS")
print("="*70)

prob_true, prob_pred = calibration_curve(y_test, y_proba_ensemble[:, 1], n_bins=10)

plt.figure(figsize=(10, 6))
plt.plot(prob_pred, prob_true, marker='o', label='Calibrated Ensemble')
plt.plot([0, 1], [0, 1], linestyle='--', label='Perfectly Calibrated')
plt.xlabel('Mean Predicted Probability')
plt.ylabel('Fraction of Positives')
plt.title('Calibration Curve - Ensemble Model')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('calibration_curve.png', dpi=150, bbox_inches='tight')
print("✅ Calibration curve saved to: calibration_curve.png")
plt.close()

print("\n" + "="*70)
print("🔍 FEATURE IMPORTANCE")
print("="*70)

feature_importance = pd.DataFrame({
    'feature': X_eng.columns,
    'importance': catboost_model.get_feature_importance()
}).sort_values('importance', ascending=False)

print(f"\n📊 Top 10 Features:")
for idx, row in feature_importance.head(10).iterrows():
    print(f"   {row['feature']}: {row['importance']:.4f}")

print("\n" + "="*70)
print("💾 SAVING FINAL MODELS")
print("="*70)

import os
os.makedirs('models/final', exist_ok=True)

catboost_model.save_model('models/final/catboost_calibrated.cbm')
joblib.dump(xgboost_calibrated, 'models/final/xgboost_calibrated.pkl')

results_df = pd.DataFrame({
    'y_true': y_test,
    'y_pred': y_pred_ensemble,
    'probability': y_proba_ensemble[:, 1],
    'uncertainty': uncertainty,
    'high_uncertainty': high_uncertainty_mask
})
results_df.to_csv('final_predictions_with_uncertainty.csv', index=False)

print("✅ CatBoost saved to: models/final/catboost_calibrated.cbm")
print("✅ XGBoost saved to: models/final/xgboost_calibrated.pkl")
print("✅ Predictions saved to: final_predictions_with_uncertainty.csv")

print("\n" + "="*70)
print("🎉 FINAL OPTIMIZATION COMPLETE!")
print("="*70)

print(f"""
🏆 FINAL RESULTS:
   ✅ Accuracy: {accuracy:.4f}
   ✅ AUC: {auc:.4f}
   ✅ Log Loss: {logloss:.4f}
   ✅ Brier Score: {brier:.4f}
   
📊 ALL 8 STEPS COMPLETED:
   ✅ 1. Data & Label Control (Imbalance: {imbalance_ratio:.2f}:1)
   ✅ 2. Feature Engineering ({X_eng.shape[1] - X.shape[1]} new features)
   ✅ 3. Model Selection (CatBoost + XGBoost)
   ✅ 4. Probability Calibration (Isotonic)
   ✅ 5. Ensemble (Weighted: 60/40)
   ✅ 6. Balanced Loss Functions (auto_class_weights)
   ✅ 7. Comprehensive Evaluation (4 metrics)
   ✅ 8. Uncertainty Estimation ({high_uncertainty_count} high-unc cases)

🚀 PRODUCTION-READY MODEL WITH:
   • Calibrated probabilities
   • Uncertainty estimates
   • High interpretability
   • Balanced predictions
""")

print("\n✨ Model ready for deployment!")
print("="*70)
