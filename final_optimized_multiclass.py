"""
FINAL OPTIMIZED TOI MODEL - MULTICLASS
=======================================
Same 8-step optimization for multiclass classification
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, log_loss
from sklearn.calibration import CalibratedClassifierCV
from collections import Counter
from catboost import CatBoostClassifier, Pool
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🚀 FINAL OPTIMIZED MULTICLASS MODEL - ALL 8 STEPS")
print("="*70)

X = pd.read_csv('X_processed_toi.csv')
y_data = pd.read_csv('y_data_toi.csv')
y = y_data['y_multi'].values

print(f"\n📦 Dataset: {X.shape[0]} samples, {X.shape[1]} features")

class_dist = Counter(y)
label_map = {0: 'Confirmed Planet', 1: 'False Positive', 2: 'Planet Candidate'}
print(f"\n✓ Class Distribution:")
for cls, count in sorted(class_dist.items()):
    pct = (count / len(y)) * 100
    print(f"   {label_map[cls]} ({cls}): {count} ({pct:.2f}%)")

max_count = max(class_dist.values())
min_count = min(class_dist.values())
imbalance_ratio = max_count / min_count
print(f"\n⚠️ Imbalance Ratio: {imbalance_ratio:.2f}:1")

X_eng = X.copy()
if 'Planet Radius' in X.columns and 'Star Radius' in X.columns:
    X_eng['Planet_to_Star_Ratio'] = X['Planet Radius'] / (X['Star Radius'] + 1e-10)
if 'Transit Depth' in X.columns and 'Planet Radius' in X.columns:
    X_eng['Depth_Radius_Ratio'] = X['Transit Depth'] / (X['Planet Radius'] + 1e-10)
if 'Orbital Period' in X.columns and 'Transit Duration' in X.columns:
    X_eng['Period_Duration_Ratio'] = X['Orbital Period'] / (X['Transit Duration'] + 1e-10)
if 'Transit Depth' in X.columns:
    X_eng['Log_Transit_Depth'] = np.log1p(X['Transit Depth'])

print(f"\n🔧 Added {X_eng.shape[1] - X.shape[1]} engineered features")

X_temp, X_test, y_temp, y_test = train_test_split(
    X_eng, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_cal, y_train, y_cal = train_test_split(
    X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
)

X_train_final, X_val, y_train_final, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)

print(f"\n📊 Splits: Train={X_train_final.shape[0]}, Val={X_val.shape[0]}, Cal={X_cal.shape[0]}, Test={X_test.shape[0]}")

print("\n🐱 Training CatBoost (Multiclass)...")
catboost_model = CatBoostClassifier(
    iterations=1500,
    learning_rate=0.05,
    depth=10,
    auto_class_weights='Balanced',
    loss_function='MultiClass',
    eval_metric='MultiClass',
    random_seed=42,
    verbose=False
)

catboost_model.fit(X_train_final, y_train_final, eval_set=Pool(X_val, y_val))
print(f"✅ CatBoost trained! Best iteration: {catboost_model.best_iteration_}")

print("\n🚀 Training XGBoost (Multiclass)...")
xgboost_model = xgb.XGBClassifier(
    n_estimators=1500,
    learning_rate=0.05,
    max_depth=10,
    objective='multi:softprob',
    eval_metric='mlogloss',
    random_state=42,
    verbosity=0
)

xgboost_model.fit(X_train_final, y_train_final, eval_set=[(X_val, y_val)], verbose=False)
print("✅ XGBoost trained!")

print("\n🎯 Calibrating models...")
catboost_calibrated = CalibratedClassifierCV(catboost_model, method='isotonic', cv='prefit')
catboost_calibrated.fit(X_cal, y_cal)

xgboost_calibrated = CalibratedClassifierCV(xgboost_model, method='isotonic', cv='prefit')
xgboost_calibrated.fit(X_cal, y_cal)
print("✅ Models calibrated!")

def ensemble_predict_proba_mc(X, weights=[0.6, 0.4]):
    proba_cb = catboost_calibrated.predict_proba(X)
    proba_xgb = xgboost_calibrated.predict_proba(X)
    return weights[0] * proba_cb + weights[1] * proba_xgb

print("\n🎭 Ensemble: 60% CatBoost + 40% XGBoost")

y_proba_ensemble = ensemble_predict_proba_mc(X_test)
y_pred_ensemble = y_proba_ensemble.argmax(axis=1)

accuracy = accuracy_score(y_test, y_pred_ensemble)
logloss = log_loss(y_test, y_proba_ensemble)

print("\n" + "="*70)
print("📊 MULTICLASS RESULTS")
print("="*70)
print(f"\n📈 Performance:")
print(f"   Accuracy: {accuracy:.4f} 🏆")
print(f"   Log Loss: {logloss:.4f}")

print(f"\n{classification_report(y_test, y_pred_ensemble, target_names=['Confirmed Planet', 'False Positive', 'Planet Candidate'])}")

proba_cb = catboost_calibrated.predict_proba(X_test)
proba_xgb = xgboost_calibrated.predict_proba(X_test)
all_probas = np.array([proba_cb, proba_xgb])
uncertainty = np.var(all_probas, axis=0).max(axis=1)

print(f"\n🎲 Uncertainty:")
print(f"   Mean: {uncertainty.mean():.4f}")
print(f"   High uncertainty cases: {(uncertainty > np.percentile(uncertainty, 90)).sum()}")

import os
os.makedirs('models/final', exist_ok=True)
catboost_model.save_model('models/final/catboost_multiclass_calibrated.cbm')
joblib.dump(xgboost_calibrated, 'models/final/xgboost_multiclass_calibrated.pkl')

results_df = pd.DataFrame({
    'y_true': y_test,
    'y_pred': y_pred_ensemble,
    'uncertainty': uncertainty
})
for i in range(y_proba_ensemble.shape[1]):
    results_df[f'prob_class_{i}'] = y_proba_ensemble[:, i]

results_df.to_csv('final_predictions_multiclass_with_uncertainty.csv', index=False)

print("\n✅ Models saved to: models/final/")
print("✅ Predictions saved!")

print(f"""
\n{'='*70}
🎉 MULTICLASS OPTIMIZATION COMPLETE!
{'='*70}

🏆 FINAL MULTICLASS RESULTS:
   ✅ Accuracy: {accuracy:.4f}
   ✅ Log Loss: {logloss:.4f}
   ✅ All 8 steps applied
   ✅ Calibrated probabilities
   ✅ Uncertainty estimates

✨ Ready for deployment!
{'='*70}
""")

