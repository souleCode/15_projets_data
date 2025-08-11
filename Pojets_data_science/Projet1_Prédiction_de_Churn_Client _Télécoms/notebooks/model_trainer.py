import joblib
import numpy as np
import pandas as pd
import optuna
import os

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve, auc
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

# --- Config ---
DATA_PATH = os.path.join("/app/Data", "processed_data.csv")
MODEL_OUT = os.path.join("/app/models", "pipeline_v1.joblib")
RANDOM_STATE = 42
N_TRIALS = 200
CV_SPLITS = 5

# --- 1. Chargement des données ---
df = pd.read_csv(DATA_PATH)
X = df.iloc[:, :-1]    # DataFrame (pour transformations)
y = df.iloc[:, -1].to_numpy()

# --- 2. Calcul du poids pour classes déséquilibrées ---
scale_pos_weight_value = int((y == 0).sum() / max(1, (y == 1).sum()))
print("scale_pos_weight value (baseline):", scale_pos_weight_value)

# 2. Définition des features
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

# 3. Préprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OrdinalEncoder(handle_unknown='ignore'), categorical_features)
    ])

pipeline = Pipeline([
    ("preproc", preprocessor),
    ("clf", XGBClassifier(random_state=RANDOM_STATE))
])

# --- 4. Optuna objective ---
def objective(trial):
    params = {
        "clf__n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "clf__max_depth": trial.suggest_int("max_depth", 3, 15),
        "clf__learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
        "clf__subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "clf__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "clf__gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "clf__min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "clf__scale_pos_weight": trial.suggest_float(
            "scale_pos_weight",
            max(1, scale_pos_weight_value * 0.8),
            max(1, scale_pos_weight_value * 1.2)
        ),
        "clf__random_state": RANDOM_STATE,
        "clf__use_label_encoder": False,
        "clf__eval_metric": "logloss"
    }

    pipeline.set_params(**params)
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipeline, X, y, scoring="recall", cv=cv, n_jobs=-1)
    return float(np.mean(scores))

# --- 5. Lancement Optuna ---
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=N_TRIALS)

best_params = study.best_trial.params
print("Best raw params (Optuna):", best_params)

# Reformater avec préfixe clf__
clf_best_params = {f"clf__{k}": v for k, v in best_params.items()}
clf_best_params.update({
    "clf__random_state": RANDOM_STATE,
    "clf__use_label_encoder": False,
    "clf__eval_metric": "logloss"
})

pipeline.set_params(**clf_best_params)

# --- 6. Split train/test et entraînement final ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
pipeline.fit(X_train, y_train)

# --- 7. Évaluation finale ---
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline.named_steps["clf"], "predict_proba") else None

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

if y_proba is not None:
    roc_auc = roc_auc_score(y_test, y_proba)
    print(f"\nROC-AUC: {roc_auc:.4f}")

# --- 8. Visualisations ---
if y_proba is not None:
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.2f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    plt.subplot(1, 2, 2)
    plt.plot(recall, precision, label=f"AUC = {auc(recall, precision):.2f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()
    plt.show()

# Feature importance
try:
    fi = pipeline.named_steps["clf"].feature_importances_
    sorted_idx = np.argsort(fi)
    plt.figure(figsize=(10, 6))
    plt.barh(np.array(X.columns)[sorted_idx], fi[sorted_idx])
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.show()
except Exception as e:
    print("Impossible d'afficher feature importance:", e)

# --- 9. Sauvegarde du pipeline ---
joblib.dump(pipeline, MODEL_OUT)
print(f"Pipeline sauvegardé dans: {MODEL_OUT}")
