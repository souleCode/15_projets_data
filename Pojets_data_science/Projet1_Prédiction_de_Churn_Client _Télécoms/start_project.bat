@echo off
echo 🚀 Démarrage du projet MLflow Churn Prediction
echo ================================================

:: Vérifier Docker
docker --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Docker n'est pas installé ou accessible
    pause
    exit /b 1
)

docker compose version >nul 2>&1
if errorlevel 1 (
    echo ❌ Docker Compose n'est pas installé
    pause
    exit /b 1
)

echo ✅ Docker et Docker Compose sont installés

:: Nettoyer les anciens conteneurs
echo 📋 Nettoyage des anciens conteneurs...
docker compose down -v 2>nul

:: Construire et démarrer les services
echo 🏗️ Construction et démarrage des services...
echo ⏳ Cela peut prendre plusieurs minutes la première fois...

:: Démarrer PostgreSQL et MLflow d'abord
echo 🐘 Démarrage de PostgreSQL...
docker compose up -d postgres

echo ⏳ Attente de PostgreSQL...
timeout /t 10 /nobreak >nul

echo 🔬 Démarrage de MLflow...
docker compose up -d mlflow

echo ⏳ Attente de MLflow...
timeout /t 20 /nobreak >nul

:: Démarrer le trainer
echo 🎯 Démarrage de l'entraînement du modèle...
docker compose up trainer

if errorlevel 1 (
    echo ❌ Erreur lors de l'entraînement
    pause
    exit /b 1
)

echo ✅ Entraînement terminé avec succès

:: Démarrer l'API
echo 🚀 Démarrage de l'API...
docker compose up -d api

echo ⏳ Attente de l'API...
timeout /t 15 /nobreak >nul

:: Démarrer le dashboard
echo 📊 Démarrage du dashboard Streamlit...
docker compose up -d dashboard

echo ⏳ Attente du dashboard...
timeout /t 10 /nobreak >nul

:: Afficher le statut final
echo.
echo 🎉 Déploiement terminé !
echo ========================
echo.
echo 📊 Services disponibles:
echo   • MLflow UI:        http://localhost:5000
echo   • API FastAPI:      http://localhost:8000
echo   • Dashboard:        http://localhost:8501
echo   • API Docs:         http://localhost:8000/docs
echo.
echo 📋 Commandes utiles:
echo   docker compose logs -f [service]     # Voir les logs
echo   docker compose ps                    # État des services
echo   docker compose down                  # Arrêter tous les services
echo   docker compose up [service]         # Redémarrer un service
echo.
echo ✅ Projet prêt ! Ouvrez http://localhost:8501 pour commencer

:: Ouvrir automatiquement le dashboard dans le navigateur
echo 🌐 Ouverture du dashboard...
start http://localhost:8501

pause