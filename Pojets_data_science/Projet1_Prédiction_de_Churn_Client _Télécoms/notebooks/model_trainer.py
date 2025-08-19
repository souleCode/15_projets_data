#!/usr/bin/env python3
"""
Model Trainer avec MLflow - Version Robuste
Résout les problèmes de type de données et de connexion MLflow
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

# Machine Learning
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb

# MLflow et Optuna
import mlflow
import mlflow.xgboost
import mlflow.sklearn
import optuna
import requests
import time

# Configuration
RANDOM_STATE = 42
CV_SPLITS = 5
N_TRIALS = 50
DATA_PATH = "/app/Data/processed_data.csv"  # Ajustez selon votre fichier
MODEL_OUT = "/app/models/pipeline_v1.joblib"

# Créer le dossier de sortie si nécessaire
os.makedirs("/app/models", exist_ok=True)

# =============================================================================
# 🔍 DIAGNOSTIC MLFLOW
# =============================================================================

def diagnose_mlflow():
    """Diagnostic complet de la connexion MLflow"""
    print("🔍 DIAGNOSTIC MLFLOW")
    print("="*50)
    
    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    print(f"URI MLflow: {MLFLOW_TRACKING_URI}")
    
    # Test de connexion HTTP
    try:
        response = requests.get(f"{MLFLOW_TRACKING_URI}/health", timeout=10)
        print(f"✅ Connexion MLflow OK (status: {response.status_code})")
    except Exception as e:
        print(f"❌ Erreur connexion MLflow: {e}")
        return False
    
    # Test client MLflow
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = mlflow.tracking.MlflowClient()
        experiments = client.search_experiments()
        print(f"✅ Client MLflow OK - {len(experiments)} expériences trouvées")
        return True
    except Exception as e:
        print(f"❌ Erreur client MLflow: {e}")
        return False

def setup_mlflow_safe():
    """Configuration MLflow avec gestion d'erreurs"""
    global USE_MLFLOW
    USE_MLFLOW = diagnose_mlflow()
    
    if not USE_MLFLOW:
        print("⚠️ MLflow désactivé - mode local uniquement")
        return
    
    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    EXPERIMENT_NAME = "Churn_Prediction_XGBoost"
    
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        
        # Gestion de l'expérience
        try:
            experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
            if experiment is None:
                experiment_id = mlflow.create_experiment(EXPERIMENT_NAME)
                print(f"✅ Expérience créée: {EXPERIMENT_NAME} (ID: {experiment_id})")
            else:
                print(f"✅ Expérience trouvée: {EXPERIMENT_NAME}")
        except Exception as e:
            print(f"⚠️ Utilisation de l'expérience par défaut: {e}")
            EXPERIMENT_NAME = "Default"
            
        mlflow.set_experiment(EXPERIMENT_NAME)
        print(f"✅ MLflow configuré - Expérience: {EXPERIMENT_NAME}")
        
    except Exception as e:
        print(f"❌ Erreur configuration MLflow: {e}")
        USE_MLFLOW = False

# =============================================================================
# 📊 CHARGEMENT ET PRÉPARATION DES DONNÉES
# =============================================================================

def load_and_prepare_data(data_path):
    """Chargement et préparation robuste des données"""
    print("📊 Chargement des données...")
    
    # Vérification du fichier
    if not os.path.exists(data_path):
        print(f"❌ Fichier non trouvé: {data_path}")
        print("📁 Fichiers disponibles dans /app/Data:")
        try:
            files = os.listdir("/app/Data")
            for f in files:
                print(f"  - {f}")
        except:
            pass
        sys.exit(1)
    
    # Chargement
    try:
        df = pd.read_csv(data_path)
        print(f"✅ Dataset chargé: {df.shape}")
    except Exception as e:
        print(f"❌ Erreur de chargement: {e}")
        sys.exit(1)
    
    # Affichage des informations
    print(f"Colonnes: {list(df.columns)}")
    print(f"Dimensions: {df.shape}")
    print(f"Valeurs manquantes: {df.isnull().sum().sum()}")
    
    # Séparation X et y
    # Supposer que la dernière colonne est la cible
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    
    # 🔧 CORRECTION PRINCIPALE: Gestion robuste du type de y
    print(f"\n🔧 Analyse de la variable cible...")
    print(f"Nom de la colonne cible: {df.columns[-1]}")
    print(f"Type original: {y.dtype}")
    print(f"Valeurs uniques: {sorted(y.unique())}")
    
    # Conversion en numpy array si nécessaire
    if hasattr(y, 'values'):
        y = y.values
    
    # Gestion des valeurs manquantes
    if pd.isna(y).any():
        print("⚠️ Valeurs manquantes détectées dans y")
        mask = ~pd.isna(y)
        X = X[mask]
        y = y[mask]
        print(f"Après nettoyage: {len(y)} échantillons")
    
    # Conversion de type robuste
    original_dtype = y.dtype
    try:
        # Si y est de type object ou string, essayer un encodage
        if y.dtype == 'object' or y.dtype.kind == 'U':
            le = LabelEncoder()
            y = le.fit_transform(y)
            print(f"✅ Encodage réalisé: {original_dtype} -> {y.dtype}")
            print(f"Mapping: {dict(zip(le.classes_, range(len(le.classes_))))}")
        
        # Si y est float, convertir en int si possible
        elif y.dtype in ['float64', 'float32']:
            if np.allclose(y, y.astype(int)):
                y = y.astype(int)
                print(f"✅ Conversion: {original_dtype} -> {y.dtype}")
            else:
                print("⚠️ Conversion impossible - valeurs non entières détectées")
                # Forcer la conversion quand même pour la classification
                y = y.astype(int)
                print("⚠️ Conversion forcée - vérifiez vos données")
        
        # Vérification finale
        unique_values = np.unique(y)
        print(f"Valeurs uniques finales: {unique_values}")
        
        # Test de np.bincount
        try:
            distribution = np.bincount(y)
            print(f"✅ Distribution des classes: {dict(enumerate(distribution))}")
        except Exception as e:
            print(f"❌ Erreur bincount: {e}")
            unique, counts = np.unique(y, return_counts=True)
            distribution = dict(zip(unique, counts))
            print(f"Distribution alternative: {distribution}")
        
    except Exception as e:
        print(f"❌ Erreur de conversion: {e}")
        sys.exit(1)
    
    print(f"✅ Données préparées: X{X.shape}, y{y.shape}")
    return X, y

# =============================================================================
# 🤖 CRÉATION DU PIPELINE
# =============================================================================

def create_pipeline(X):
    """Création du pipeline de préprocessing et modélisation"""
    print("🤖 Création du pipeline...")
    
    # Identification des types de colonnes
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    print(f"Features numériques: {len(numeric_features)}")
    print(f"Features catégorielles: {len(categorical_features)}")
    
    # Préprocessing
    preprocessors = []
    
    if numeric_features:
        preprocessors.append(('num', StandardScaler(), numeric_features))
    
    if categorical_features:
        from sklearn.preprocessing import OneHotEncoder
        preprocessors.append(('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features))
    
    preprocessor = ColumnTransformer(preprocessors) if preprocessors else None
    
    # Pipeline complet
    if preprocessor:
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('clf', xgb.XGBClassifier(
                random_state=RANDOM_STATE,
                use_label_encoder=False,
                eval_metric='logloss'
            ))
        ])
    else:
        pipeline = Pipeline([
            ('clf', xgb.XGBClassifier(
                random_state=RANDOM_STATE,
                use_label_encoder=False,
                eval_metric='logloss'
            ))
        ])
    
    print("✅ Pipeline créé")
    return pipeline

# =============================================================================
# 🎯 OPTIMISATION OPTUNA
# =============================================================================

def objective(trial, pipeline, X, y):
    """Fonction objective pour Optuna"""
    if USE_MLFLOW:
        run = mlflow.start_run(nested=True)
    
    try:
        # Paramètres à optimiser
        params = {
            "clf__n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "clf__max_depth": trial.suggest_int("max_depth", 3, 15),
            "clf__learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
            "clf__subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "clf__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "clf__gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "clf__min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "clf__scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 10.0),
            "clf__random_state": RANDOM_STATE,
            "clf__use_label_encoder": False,
            "clf__eval_metric": "logloss"
        }
        
        # Log des paramètres
        if USE_MLFLOW:
            mlflow.log_params({k.replace("clf__", ""): v for k, v in params.items()})
        
        # Configuration du pipeline
        pipeline.set_params(**params)
        
        # Validation croisée
        cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(pipeline, X, y, scoring="recall", cv=cv, n_jobs=-1)
        
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        
        # Log des métriques
        if USE_MLFLOW:
            mlflow.log_metric("cv_recall_mean", mean_score)
            mlflow.log_metric("cv_recall_std", std_score)
            mlflow.log_metric("trial_number", trial.number)
        
        print(f"Trial {trial.number}: Recall = {mean_score:.4f} (±{std_score:.4f})")
        
        return mean_score
        
    except Exception as e:
        print(f"❌ Erreur dans trial {trial.number}: {e}")
        if USE_MLFLOW:
            mlflow.log_metric("trial_error", 1)
        return 0.0
    finally:
        if USE_MLFLOW:
            mlflow.end_run()

# =============================================================================
# 🚀 ENTRAÎNEMENT PRINCIPAL
# =============================================================================

def train_model_with_optuna(X, y, pipeline):
    """Entraînement avec optimisation Optuna"""
    print(f"🚀 Lancement de l'optimisation Optuna ({N_TRIALS} trials)...")
    
    if USE_MLFLOW:
        mlflow.start_run(run_name="Optuna_Optimization")
    
    try:
        # Création de l'étude Optuna
        study = optuna.create_study(direction='maximize')
        study.optimize(
            lambda trial: objective(trial, pipeline, X, y), 
            n_trials=N_TRIALS,
            show_progress_bar=True
        )
        
        # Meilleurs paramètres
        best_params = study.best_params
        print(f"✅ Optimisation terminée!")
        print(f"Meilleur score: {study.best_value:.4f}")
        print(f"Meilleurs paramètres: {best_params}")
        
        # Configuration du pipeline final
        final_params = {f"clf__{k}": v for k, v in best_params.items()}
        final_params.update({
            "clf__random_state": RANDOM_STATE,
            "clf__use_label_encoder": False,
            "clf__eval_metric": "logloss"
        })
        
        pipeline.set_params(**final_params)
        
        # Entraînement final
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
        )
        
        print("🔄 Entraînement final...")
        pipeline.fit(X_train, y_train)
        
        # Évaluation
        y_pred = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"✅ Accuracy finale: {accuracy:.4f}")
        print("\n📊 Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Log MLflow
        if USE_MLFLOW:
            mlflow.log_params(best_params)
            mlflow.log_metric("final_accuracy", accuracy)
            mlflow.sklearn.log_model(pipeline, "model")
        
        return pipeline
        
    except Exception as e:
        print(f"❌ Erreur d'entraînement: {e}")
        raise
    finally:
        if USE_MLFLOW:
            mlflow.end_run()

def train_simple_model(X, y, pipeline):
    """Entraînement simple sans optimisation"""
    print("🔄 Entraînement simple (sans optimisation)...")
    
    # Split des données
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    
    # Paramètres par défaut
    default_params = {
        "clf__n_estimators": 100,
        "clf__max_depth": 6,
        "clf__learning_rate": 0.1,
        "clf__random_state": RANDOM_STATE,
        "clf__use_label_encoder": False,
        "clf__eval_metric": "logloss"
    }
    
    pipeline.set_params(**default_params)
    pipeline.fit(X_train, y_train)
    
    # Évaluation
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"✅ Accuracy: {accuracy:.4f}")
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred))
    
    return pipeline

# =============================================================================
# 🎯 POINT D'ENTRÉE PRINCIPAL
# =============================================================================

def main():
    """Fonction principale"""
    print("🚀 DÉMARRAGE DU MODEL TRAINER")
    print("="*50)
    
    # Variables globales
    global USE_MLFLOW
    USE_MLFLOW = True
    
    # Configuration MLflow
    setup_mlflow_safe()
    
    # Chargement des données
    X, y = load_and_prepare_data(DATA_PATH)
    
    # Création du pipeline
    pipeline = create_pipeline(X)
    
    # Entraînement
    try:
        if USE_MLFLOW:
            trained_pipeline = train_model_with_optuna(X, y, pipeline)
        else:
            trained_pipeline = train_simple_model(X, y, pipeline)
        
        # Sauvegarde
        print(f"💾 Sauvegarde du modèle: {MODEL_OUT}")
        joblib.dump(trained_pipeline, MODEL_OUT)
        print("✅ Modèle sauvegardé avec succès!")
        
    except Exception as e:
        print(f"❌ Erreur lors de l'entraînement: {e}")
        # Essayer un entraînement simple en fallback
        print("🔄 Tentative d'entraînement simple...")
        trained_pipeline = train_simple_model(X, y, pipeline)
        joblib.dump(trained_pipeline, MODEL_OUT)
        print("✅ Modèle sauvegardé (mode fallback)!")
    
    print("\n🎉 ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")

if __name__ == "__main__":
    main()