# api.py
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Union
import os
from fastapi.middleware.cors import CORSMiddleware
import logging

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "/app/models/pipeline_v1.joblib")

app = FastAPI(title="XGBoost Pipeline Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Instances(BaseModel):
    instances: List[List[Union[float, int, str]]]   # Accepter différents types

class InstancesDict(BaseModel):
    instances: List[Dict[str, Any]]

# Variables globales
model = None
feature_columns = None

def load_model_and_features():
    """Charge le modèle et récupère les informations sur les features"""
    global model, feature_columns
    
    try:
        model = joblib.load(MODEL_PATH)
        logger.info(f"Modèle chargé depuis: {MODEL_PATH}")
        
        # Récupérer les noms des features si disponible
        if hasattr(model, 'feature_names_in_'):
            feature_columns = model.feature_names_in_.tolist()
            logger.info(f"Features du modèle: {feature_columns}")
        else:
            # Essayer de récupérer depuis le preprocessor
            if hasattr(model, 'named_steps') and 'preproc' in model.named_steps:
                preprocessor = model.named_steps['preproc']
                if hasattr(preprocessor, 'feature_names_in_'):
                    feature_columns = preprocessor.feature_names_in_.tolist()
                    logger.info(f"Features du preprocessor: {feature_columns}")
        
        return True
    except Exception as e:
        logger.error(f"Erreur chargement modèle: {e}")
        return False

# Chargement du pipeline à l'initialisation
if not load_model_and_features():
    logger.warning("Modèle non chargé au démarrage")

@app.get("/health")
def health():
    return {
        "status": "ok", 
        "model_loaded": model is not None,
        "feature_columns": feature_columns,
        "model_path": MODEL_PATH
    }

@app.get("/model-info")
def model_info():
    """Informations détaillées sur le modèle"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    info = {
        "model_type": str(type(model)),
        "feature_columns": feature_columns,
        "n_features": len(feature_columns) if feature_columns else "unknown"
    }
    
    # Si c'est un pipeline, obtenir des infos sur les étapes
    if hasattr(model, 'named_steps'):
        info["pipeline_steps"] = list(model.named_steps.keys())
    
    return info

@app.post("/predict")
def predict(payload: Instances):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    logger.info(f"Prédiction demandée pour {len(payload.instances)} instances")
    logger.info(f"Première instance: {payload.instances[0] if payload.instances else 'None'}")
    
    try:
        # Convertir en DataFrame si on a les noms des colonnes
        if feature_columns:
            # Vérifier que le nombre de features correspond
            for i, instance in enumerate(payload.instances):
                if len(instance) != len(feature_columns):
                    raise HTTPException(
                        status_code=400, 
                        detail=f"Instance {i}: Expected {len(feature_columns)} features, got {len(instance)}"
                    )
            
            # Créer DataFrame avec les noms de colonnes
            df = pd.DataFrame(payload.instances, columns=feature_columns)
            logger.info(f"DataFrame créé avec colonnes: {df.columns.tolist()}")
            logger.info(f"Types de données: {df.dtypes.to_dict()}")
            
            preds = model.predict(df).tolist()
        else:
            # Fallback: utiliser numpy array
            X = np.array(payload.instances, dtype=float)
            preds = model.predict(X).tolist()
            
    except ValueError as e:
        logger.error(f"Erreur de format: {e}")
        raise HTTPException(status_code=400, detail=f"Erreur de format des données: {str(e)}")
    except Exception as e:
        logger.error(f"Erreur de prédiction: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors de la prédiction: {str(e)}")
    
    logger.info(f"Prédictions: {preds}")
    return {"predictions": preds}

@app.post("/predict_proba")
def predict_proba(payload: Instances):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    logger.info(f"Probabilités demandées pour {len(payload.instances)} instances")
    
    if not hasattr(model, "predict_proba"):
        raise HTTPException(status_code=400, detail="Model does not support predict_proba")
    
    try:
        # Même logique que predict
        if feature_columns:
            for i, instance in enumerate(payload.instances):
                if len(instance) != len(feature_columns):
                    raise HTTPException(
                        status_code=400, 
                        detail=f"Instance {i}: Expected {len(feature_columns)} features, got {len(instance)}"
                    )
            
            df = pd.DataFrame(payload.instances, columns=feature_columns)
            probs = model.predict_proba(df)[:, 1].tolist()
        else:
            X = np.array(payload.instances, dtype=float)
            probs = model.predict_proba(X)[:, 1].tolist()
            
    except ValueError as e:
        logger.error(f"Erreur de format: {e}")
        raise HTTPException(status_code=400, detail=f"Erreur de format des données: {str(e)}")
    except Exception as e:
        logger.error(f"Erreur de probabilité: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors du calcul des probabilités: {str(e)}")
    
    logger.info(f"Probabilités: {probs}")
    return {"probabilities": probs}

@app.post("/predict_from_dict")
def predict_from_dict(payload: InstancesDict):
    """
    Si tu veux envoyer {"instances":[{"feat1":v,"feat2":v2,...}, ...]}
    Il faut que l'ordre des colonnes corresponde à celui du training CSV.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    list_dicts = payload.instances
    if len(list_dicts) == 0:
        raise HTTPException(status_code=400, detail="No instances provided")

    logger.info(f"Prédiction avec dictionnaires pour {len(list_dicts)} instances")
    logger.info(f"Première instance: {list_dicts[0] if list_dicts else 'None'}")

    try:
        if feature_columns:
            # Utiliser l'ordre des features du modèle
            data_list = []
            for inst in list_dicts:
                row = []
                for col in feature_columns:
                    if col not in inst:
                        raise HTTPException(status_code=400, detail=f"Missing feature: {col}")
                    row.append(inst[col])
                data_list.append(row)
            
            df = pd.DataFrame(data_list, columns=feature_columns)
            preds = model.predict(df).tolist()
        else:
            # Fallback: utiliser l'ordre des clés du premier dictionnaire
            first_keys = list(list_dicts[0].keys())
            data_array = np.array([[inst.get(k, np.nan) for k in first_keys] for inst in list_dicts], dtype=float)
            preds = model.predict(data_array).tolist()
            
    except Exception as e:
        logger.error(f"Erreur predict_from_dict: {e}")
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")

    return {"predictions": preds}