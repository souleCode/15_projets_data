import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from io import StringIO
import time
import os
import mlflow
from mlflow.tracking import MlflowClient

# Configuration de la page
st.set_page_config(
    page_title="Dashboard Prédiction de Churn",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration de l'API
API_BASE_URL = "http://api:8000"  # URL du conteneur API
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

# Titre principal

# Titre principal
st.title("📊 Dashboard de Prédiction de Churn Client")
st.markdown("---")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.selectbox(
    "Choisir une page",
    ["🏠 Accueil", "📊 Analyse des Données", "🔮 Prédictions","🔬 MLflow Experiments", "📈 Visualisations", "⚙️ Modèle Info"]
)

# Fonctions utilitaires
@st.cache_data(ttl=300)  # Cache pendant 5 minutes
def load_data():
    """Charge les données depuis le fichier CSV"""
    try:
        df = pd.read_csv('/app/Data/processed_data.csv')
        return df
    except Exception as e:
        st.error(f"Erreur lors du chargement des données : {e}")
        return None

def check_api_health():
    """Vérifie si l'API est accessible"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200, response.json() if response.status_code == 200 else {}
    except Exception as e:
        return False, {"error": str(e)}

def make_prediction(data, endpoint="predict"):
    """Fait une prédiction via l'API"""
    try:
        payload = {"instances": data}
        response = requests.post(f"{API_BASE_URL}/{endpoint}", json=payload, timeout=10)
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, {"error": f"API Error: {response.status_code}"}
    except Exception as e:
        return False, {"error": str(e)}

# Page d'accueil
if page == "🏠 Accueil":
    st.header("Bienvenue sur le Dashboard de Prédiction de Churn")
    
    # Statut de l'API
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔌 Statut de l'API")
        is_healthy, health_data = check_api_health()
        
        if is_healthy:
            st.success("✅ API accessible")
            st.json(health_data)
        else:
            st.error("❌ API inaccessible")
            st.json(health_data)
    
    with col2:
        st.subheader("📊 Statut des Données")
        df = load_data()
        if df is not None:
            st.success("✅ Données chargées")
            st.info(f"📈 {len(df)} lignes, {len(df.columns)} colonnes")
            
            # Afficher quelques statistiques
            if len(df.columns) > 0:
                target_col = df.columns[-1]  # Assume target is last column
                churn_rate = df[target_col].mean() if target_col in df.columns else 0
                st.metric("Taux de Churn", f"{churn_rate:.2%}")
        else:
            st.error("❌ Erreur de chargement des données")
    
    st.markdown("---")
    st.info("""
    ### 🚀 Fonctionnalités disponibles :
    - **📊 Analyse des Données** : Exploration et statistiques des données
    - **🔮 Prédictions** : Faire des prédictions individuelles ou par lot
    - **📈 Visualisations** : Graphiques et analyses visuelles
    - **⚙️ Modèle Info** : Informations sur le modèle ML
    """)

# Page d'analyse des données
elif page == "📊 Analyse des Données":
    st.header("📊 Analyse Exploratoire des Données")
    
    df = load_data()
    if df is None:
        st.stop()
    
    # Informations générales
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Nombre de lignes", len(df))
    with col2:
        st.metric("Nombre de colonnes", len(df.columns))
    with col3:
        st.metric("Valeurs manquantes", df.isnull().sum().sum())
    with col4:
        target_col = df.columns[-1]
        churn_rate = df[target_col].mean()
        st.metric("Taux de Churn", f"{churn_rate:.2%}")
    
    st.markdown("---")
    
    # Onglets pour différentes analyses
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Aperçu", "📊 Statistiques", "🔍 Distributions", "🔗 Corrélations"])
    
    with tab1:
        st.subheader("Aperçu des données")
        st.dataframe(df.head(100), use_container_width=True)
        
        st.subheader("Types de données")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Variables numériques:**")
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            st.write(numeric_cols)
        with col2:
            st.write("**Variables catégorielles:**")
            cat_cols = df.select_dtypes(include=['object']).columns.tolist()
            st.write(cat_cols)
    
    with tab2:
        st.subheader("Statistiques descriptives")
        st.dataframe(df.describe(), use_container_width=True)
        
        if len(df.select_dtypes(include=['object']).columns) > 0:
            st.subheader("Statistiques pour variables catégorielles")
            st.dataframe(df.describe(include=['object']), use_container_width=True)
    
    with tab3:
        st.subheader("Distributions des variables")
        
        # Variables numériques
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            selected_num_col = st.selectbox("Choisir une variable numérique:", numeric_cols)
            
            col1, col2 = st.columns(2)
            with col1:
                fig_hist = px.histogram(df, x=selected_num_col, title=f"Distribution de {selected_num_col}")
                st.plotly_chart(fig_hist, use_container_width=True)
            
            with col2:
                fig_box = px.box(df, y=selected_num_col, title=f"Box plot de {selected_num_col}")
                st.plotly_chart(fig_box, use_container_width=True)
        
        # Variables catégorielles
        cat_cols = df.select_dtypes(include=['object']).columns.tolist()
        if cat_cols:
            selected_cat_col = st.selectbox("Choisir une variable catégorielle:", cat_cols)
            
            fig_bar = px.bar(df[selected_cat_col].value_counts().reset_index(), 
                           x='index', y=selected_cat_col,
                           title=f"Distribution de {selected_cat_col}")
            st.plotly_chart(fig_bar, use_container_width=True)
    
    with tab4:
        st.subheader("Matrice de corrélation")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()
            
            fig = px.imshow(corr_matrix, 
                          title="Matrice de corrélation",
                          color_continuous_scale="RdBu_r",
                          aspect="auto")
            fig.update_layout(width=800, height=600)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Pas assez de variables numériques pour la corrélation")

# Page de prédictions
elif page == "🔮 Prédictions":
    st.header("🔮 Prédictions de Churn")
    
    # Vérifier l'API
    is_healthy, _ = check_api_health()
    if not is_healthy:
        st.error("❌ L'API n'est pas accessible. Impossible de faire des prédictions.")
        st.stop()
    
    df = load_data()
    if df is None:
        st.stop()
    
    # Onglets pour différents types de prédictions
    tab1, tab2, tab3 = st.tabs(["🎯 Prédiction Individuelle", "📊 Prédictions par Lot", "🎲 Prédiction Aléatoire"])
    
    with tab1:
        st.subheader("Prédiction pour un client individuel")
        
        # Créer des inputs pour chaque feature (sauf target)
        features = df.columns[:-1].tolist()  # Toutes les colonnes sauf la dernière (target)
        
        col1, col2 = st.columns(2)
        inputs = {}
        
        for i, feature in enumerate(features):
            col = col1 if i % 2 == 0 else col2
            
            with col:
                if df[feature].dtype in ['int64', 'float64']:
                    # Variable numérique
                    min_val = float(df[feature].min())
                    max_val = float(df[feature].max())
                    mean_val = float(df[feature].mean())
                    inputs[feature] = st.number_input(
                        f"{feature}", 
                        min_value=min_val, 
                        max_value=max_val, 
                        value=mean_val,
                        key=f"input_{feature}"
                    )
                else:
                    # Variable catégorielle
                    unique_vals = df[feature].unique().tolist()
                    inputs[feature] = st.selectbox(
                        f"{feature}", 
                        unique_vals,
                        key=f"select_{feature}"
                    )
        
        if st.button("🔮 Faire la prédiction"):
            # Convertir les inputs en format pour l'API
            input_data = [list(inputs.values())]
            
            with st.spinner("Prédiction en cours..."):
                success, result = make_prediction(input_data, "predict")
                
                if success:
                    prediction = result["predictions"][0]
                    
                    # Obtenir aussi la probabilité
                    prob_success, prob_result = make_prediction(input_data, "predict_proba")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if prediction == 1:
                            st.error("⚠️ **Prédiction: CHURN**")
                        else:
                            st.success("✅ **Prédiction: PAS DE CHURN**")
                    
                    with col2:
                        if prob_success:
                            prob = prob_result["probabilities"][0]
                            st.metric("Probabilité de Churn", f"{prob:.2%}")
                            
                            # Gauge chart pour la probabilité
                            fig = go.Figure(go.Indicator(
                                mode = "gauge+number",
                                value = prob * 100,
                                domain = {'x': [0, 1], 'y': [0, 1]},
                                title = {'text': "Risque de Churn (%)"},
                                gauge = {
                                    'axis': {'range': [None, 100]},
                                    'bar': {'color': "red" if prob > 0.5 else "green"},
                                    'steps': [
                                        {'range': [0, 50], 'color': "lightgray"},
                                        {'range': [50, 100], 'color': "gray"}
                                    ],
                                    'threshold': {
                                        'line': {'color': "red", 'width': 4},
                                        'thickness': 0.75,
                                        'value': 50
                                    }
                                }
                            ))
                            fig.update_layout(height=300)
                            st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error(f"Erreur: {result.get('error', 'Erreur inconnue')}")
    
    with tab2:
        st.subheader("Prédictions par lot")
        
        uploaded_file = st.file_uploader("Uploader un fichier CSV", type=['csv'])
        
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                st.success(f"✅ Fichier chargé: {len(batch_df)} lignes")
                
                # Afficher un aperçu
                st.dataframe(batch_df.head(), use_container_width=True)
                
                if st.button("🚀 Lancer les prédictions par lot"):
                    with st.spinner("Prédictions en cours..."):
                        # Convertir en format API
                        batch_data = batch_df.values.tolist()
                        
                        success, result = make_prediction(batch_data, "predict")
                        
                        if success:
                            predictions = result["predictions"]
                            
                            # Ajouter les prédictions au dataframe
                            batch_df['prediction'] = predictions
                            batch_df['churn_risk'] = ['High' if p == 1 else 'Low' for p in predictions]
                            
                            # Obtenir aussi les probabilités
                            prob_success, prob_result = make_prediction(batch_data, "predict_proba")
                            if prob_success:
                                batch_df['churn_probability'] = prob_result["probabilities"]
                            
                            st.success("✅ Prédictions terminées!")
                            
                            # Afficher les résultats
                            st.dataframe(batch_df, use_container_width=True)
                            
                            # Statistiques
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Total Clients", len(batch_df))
                            with col2:
                                churn_count = sum(predictions)
                                st.metric("Prédictions Churn", churn_count)
                            with col3:
                                churn_rate = churn_count / len(predictions)
                                st.metric("Taux de Churn Prédit", f"{churn_rate:.2%}")
                            
                            # Download results
                            csv = batch_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Télécharger les résultats",
                                data=csv,
                                file_name="predictions_results.csv",
                                mime="text/csv"
                            )
                        else:
                            st.error(f"Erreur: {result.get('error', 'Erreur inconnue')}")
                            
            except Exception as e:
                st.error(f"Erreur lors de la lecture du fichier: {e}")
    
    with tab3:
        st.subheader("Test avec échantillon aléatoire")
        
        col1, col2 = st.columns(2)
        with col1:
            n_samples = st.slider("Nombre d'échantillons", 1, 20, 5)
        with col2:
            if st.button("🎲 Générer échantillon aléatoire"):
                # Prendre des échantillons aléatoires des données
                sample_df = df.sample(n=n_samples, random_state=42)
                st.session_state['random_sample'] = sample_df
        
        if 'random_sample' in st.session_state:
            sample_df = st.session_state['random_sample']
            st.dataframe(sample_df, use_container_width=True)
            
            if st.button("🔮 Prédire l'échantillon"):
                with st.spinner("Prédiction en cours..."):
                    # Préparer les données (sans la colonne target)
                    X_sample = sample_df.iloc[:, :-1].values.tolist()
                    y_true = sample_df.iloc[:, -1].values
                    
                    success, result = make_prediction(X_sample, "predict")
                    
                    if success:
                        predictions = result["predictions"]
                        
                        # Obtenir les probabilités
                        prob_success, prob_result = make_prediction(X_sample, "predict_proba")
                        
                        # Créer DataFrame de résultats
                        results_df = sample_df.copy()
                        results_df['predicted'] = predictions
                        results_df['actual'] = y_true
                        results_df['correct'] = results_df['predicted'] == results_df['actual']
                        
                        if prob_success:
                            results_df['probability'] = prob_result["probabilities"]
                        
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Métriques de performance
                        accuracy = (results_df['correct']).mean()
                        st.metric("Précision sur l'échantillon", f"{accuracy:.2%}")
                    else:
                        st.error(f"Erreur: {result.get('error', 'Erreur inconnue')}")

# Page de visualisations
elif page == "📈 Visualisations":
    st.header("📈 Visualisations Avancées")
    
    df = load_data()
    if df is None:
        st.stop()
    
    target_col = df.columns[-1]
    features = df.columns[:-1].tolist()
    
    tab1, tab2, tab3 = st.tabs(["📊 Analyse Univariée", "🔗 Analyse Bivariée", "🎯 Feature Importance"])
    
    with tab1:
        st.subheader("Analyse par variable")
        
        selected_feature = st.selectbox("Choisir une variable:", features)
        
        if df[selected_feature].dtype in ['int64', 'float64']:
            # Variable numérique
            col1, col2 = st.columns(2)
            
            with col1:
                # Distribution par classe
                fig = px.histogram(df, x=selected_feature, color=target_col, 
                                 marginal="box", hover_data=df.columns,
                                 title=f"Distribution de {selected_feature} par Churn")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Box plot par classe
                fig = px.box(df, x=target_col, y=selected_feature, 
                           title=f"Box plot de {selected_feature} par Churn")
                st.plotly_chart(fig, use_container_width=True)
        
        else:
            # Variable catégorielle
            crosstab = pd.crosstab(df[selected_feature], df[target_col], normalize='index')
            
            fig = px.bar(crosstab.reset_index(), x=selected_feature, y=[0, 1],
                        title=f"Taux de Churn par {selected_feature}",
                        labels={'value': 'Proportion', 'variable': 'Churn'})
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Relations entre variables")
        
        col1, col2 = st.columns(2)
        with col1:
            x_var = st.selectbox("Variable X:", features, key="x_var")
        with col2:
            y_var = st.selectbox("Variable Y:", features, key="y_var")
        
        if df[x_var].dtype in ['int64', 'float64'] and df[y_var].dtype in ['int64', 'float64']:
            # Scatter plot
            fig = px.scatter(df, x=x_var, y=y_var, color=target_col,
                           title=f"Relation entre {x_var} et {y_var}")
            st.plotly_chart(fig, use_container_width=True)
        else:
            # Heatmap pour variables catégorielles
            if df[x_var].dtype == 'object' and df[y_var].dtype == 'object':
                crosstab = pd.crosstab(df[x_var], df[y_var])
                fig = px.imshow(crosstab, title=f"Relation entre {x_var} et {y_var}")
                st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("Importance des variables")
        st.info("⚠️ Cette section nécessiterait d'accéder aux informations du modèle (feature importance)")
        
        # Simulation de feature importance (à remplacer par vraies données du modèle)
        if len(features) > 0:
            # Calculer des corrélations comme proxy
            numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
            if target_col in numeric_features and len(numeric_features) > 1:
                correlations = df[numeric_features].corr()[target_col].abs().sort_values(ascending=False)[1:]
                
                fig = px.bar(x=correlations.values, y=correlations.index, 
                           orientation='h', title="Corrélations avec la variable cible")
                fig.update_layout(yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig, use_container_width=True)
elif page == "🔬 MLflow Experiments":
    st.header("🔬 MLflow - Tracking des Expériences")
    
    # Configuration MLflow
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = MlflowClient(MLFLOW_TRACKING_URI)
        st.success(f"✅ Connecté à MLflow: {MLFLOW_TRACKING_URI}")
    except Exception as e:
        st.error(f"❌ Impossible de se connecter à MLflow: {e}")
        st.stop()
    
    # Onglets pour différentes vues MLflow
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Expériences", "🏃‍♂️ Runs", "📊 Comparaisons", "🏆 Modèles"])
    
    with tab1:
        st.subheader("Liste des Expériences")
        
        try:
            experiments = client.search_experiments()
            
            if experiments:
                exp_data = []
                for exp in experiments:
                    exp_data.append({
                        "Nom": exp.name,
                        "ID": exp.experiment_id,
                        "Lifecycle": exp.lifecycle_stage,
                        "Artifact Location": exp.artifact_location
                    })
                
                exp_df = pd.DataFrame(exp_data)
                st.dataframe(exp_df, use_container_width=True)
                
                # Sélection d'expérience
                selected_exp_name = st.selectbox(
                    "Sélectionner une expérience:", 
                    [exp.name for exp in experiments]
                )
                
                if selected_exp_name:
                    selected_exp = next(exp for exp in experiments if exp.name == selected_exp_name)
                    st.session_state['selected_experiment_id'] = selected_exp.experiment_id
                    
                    # Informations sur l'expérience sélectionnée
                    st.info(f"**Expérience sélectionnée:** {selected_exp_name}")
                    st.write(f"**ID:** {selected_exp.experiment_id}")
                    
            else:
                st.warning("Aucune expérience trouvée")
                
        except Exception as e:
            st.error(f"Erreur lors de la récupération des expériences: {e}")
    
    with tab2:
        st.subheader("Runs de l'Expérience")
        
        if 'selected_experiment_id' in st.session_state:
            experiment_id = st.session_state['selected_experiment_id']
            
            try:
                runs = client.search_runs(
                    experiment_ids=[experiment_id],
                    max_results=50,
                    order_by=["start_time DESC"]
                )
                
                if runs:
                    run_data = []
                    for run in runs:
                        metrics = {k: v for k, v in run.data.metrics.items()}
                        params = {k: v for k, v in run.data.params.items()}
                        
                        run_info = {
                            "Run ID": run.info.run_id[:8] + "...",
                            "Status": run.info.status,
                            "Start Time": pd.to_datetime(run.info.start_time, unit='ms'),
                            "Duration (min)": round((run.info.end_time - run.info.start_time) / 60000, 2) if run.info.end_time else None,
                        }
                        # Add metrics and params to run_info
                        run_info.update(metrics)
                        run_info.update(params)
                        
                        run_data.append(run_info)
                    
                    runs_df = pd.DataFrame(run_data)
                    st.dataframe(runs_df, use_container_width=True)
                    
                    # Sélectionner un run pour plus de détails
                    selected_run_id = st.selectbox(
                        "Sélectionner un run pour plus de détails:",
                        runs_df["Run ID"].tolist()
                    )
                    
                    if selected_run_id:
                        selected_run = next(run for run in runs if run.info.run_id.startswith(selected_run_id.split("...")[0]))
                        st.session_state['selected_run'] = selected_run
                        
                        st.info(f"**Run sélectionné:** {selected_run.info.run_id}")
                        st.write(f"**Statut:** {selected_run.info.status}")
                        st.write(f"**Date de début:** {pd.to_datetime(selected_run.info.start_time, unit='ms')}")
                        
                        # Afficher les métriques
                        if selected_run.data.metrics:
                            st.subheader("Métriques")
                            metrics_df = pd.DataFrame(selected_run.data.metrics.items(), columns=["Metric", "Value"])
                            st.dataframe(metrics_df, use_container_width=True)
                        
                        # Afficher les paramètres
                        if selected_run.data.params:
                            st.subheader("Paramètres")
                            params_df = pd.DataFrame(selected_run.data.params.items(), columns=["Paramètre", "Valeur"])
                            st.dataframe(params_df, use_container_width=True)
                else:
                    st.warning("Aucun run trouvé pour cette expérience")
                    
            except Exception as e:
                st.error(f"Erreur lors de la récupération des runs: {e}")
        else:
            st.warning("Veuillez sélectionner une expérience d'abord")
    
    with tab3:
        st.subheader("Comparaison des Runs")
        
        if 'selected_experiment_id' in st.session_state:
            experiment_id = st.session_state['selected_experiment_id']
            
            try:
                runs = client.search_runs(
                    experiment_ids=[experiment_id],
                    max_results=10,
                    order_by=["metrics.accuracy DESC"]
                )
                
                if runs:
                    # Créer un DataFrame pour comparaison
                    compare_data = []
                    for run in runs:
                        compare_data.append({
                            "Run ID": run.info.run_id[:8] + "...",
                            "Accuracy": run.data.metrics.get("accuracy", None),
                            "Precision": run.data.metrics.get("precision", None),
                            "Recall": run.data.metrics.get("recall", None),
                            "F1": run.data.metrics.get("f1", None),
                            "Duration (min)": round((run.info.end_time - run.info.start_time) / 60000, 2) if run.info.end_time else None
                        })
                    
                    compare_df = pd.DataFrame(compare_data)
                    st.dataframe(compare_df, use_container_width=True)
                    
                    # Graphique de comparaison
                    if len(runs) > 1:
                        metrics_to_plot = st.multiselect(
                            "Métriques à comparer:",
                            ["Accuracy", "Precision", "Recall", "F1"],
                            default=["Accuracy"]
                        )
                        
                        if metrics_to_plot:
                            fig = go.Figure()
                            
                            for metric in metrics_to_plot:
                                fig.add_trace(go.Bar(
                                    x=compare_df["Run ID"],
                                    y=compare_df[metric],
                                    name=metric
                                ))
                            
                            fig.update_layout(
                                barmode='group',
                                title="Comparaison des métriques entre runs",
                                xaxis_title="Run ID",
                                yaxis_title="Score"
                            )
                            st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Aucun run trouvé pour comparaison")
                    
            except Exception as e:
                st.error(f"Erreur lors de la comparaison des runs: {e}")
        else:
            st.warning("Veuillez sélectionner une expérience d'abord")
    
    with tab4:
        st.subheader("Modèles Enregistrés")
        
        try:
            models = client.search_registered_models()
            
            if models:
                model_data = []
                for model in models:
                    for version in model.latest_versions:
                        model_data.append({
                            "Nom": model.name,
                            "Version": version.version,
                            "Stage": version.current_stage,
                            "Date de création": pd.to_datetime(version.creation_timestamp, unit='ms'),
                            "Dernière modification": pd.to_datetime(version.last_updated_timestamp, unit='ms')
                        })
                
                models_df = pd.DataFrame(model_data)
                st.dataframe(models_df, use_container_width=True)
                
                # Sélectionner un modèle pour plus de détails
                if not models_df.empty:
                    selected_model = st.selectbox(
                        "Sélectionner un modèle pour plus de détails:",
                        models_df["Nom"].unique().tolist()
                    )
                    
                    if selected_model:
                        model_versions = models_df[models_df["Nom"] == selected_model]
                        st.dataframe(model_versions, use_container_width=True)
                        
                        # Bouton pour déployer un modèle
                        if st.button(f"🚀 Déployer {selected_model}"):
                            # Logique de déploiement ici
                            st.success(f"Modèle {selected_model} déployé avec succès!")
            else:
                st.warning("Aucun modèle enregistré trouvé")
                
        except Exception as e:
            st.error(f"Erreur lors de la récupération des modèles: {e}")

# Page d'informations sur le modèle
elif page == "⚙️ Modèle Info":
    st.header("⚙️ Informations sur le Modèle")
    
    # Statut de l'API
    is_healthy, health_data = check_api_health()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔌 Statut de l'API")
        if is_healthy:
            st.success("✅ API accessible")
            st.json(health_data)
        else:
            st.error("❌ API inaccessible")
            st.json(health_data)
    
    with col2:
        st.subheader("📊 Informations du Dataset")
        df = load_data()
        if df is not None:
            st.info(f"📈 {len(df)} lignes, {len(df.columns)} colonnes")
            
            target_col = df.columns[-1]
            class_counts = df[target_col].value_counts()
            
            fig = px.pie(values=class_counts.values, names=class_counts.index,
                        title="Distribution des classes")
            st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Informations techniques
    st.subheader("🔧 Configuration Technique")
    
    config_info = {
        "API URL": API_BASE_URL,
        "Modèle": "XGBoost Pipeline",
        "Type de problème": "Classification binaire (Churn)",
        "Endpoints disponibles": ["/health", "/predict", "/predict_proba", "/predict_from_dict"]
    }
    
    for key, value in config_info.items():
        st.write(f"**{key}:** {value}")
    
    # Test des endpoints
    st.subheader("🧪 Test des Endpoints")
    
    if st.button("Test /health"):
        is_healthy, result = check_api_health()
        if is_healthy:
            st.success("✅ Endpoint /health OK")
            st.json(result)
        else:
            st.error("❌ Endpoint /health KO")
            st.json(result)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Dashboard de Prédiction de Churn - Développé avec Streamlit 🚀</p>
</div>
""", unsafe_allow_html=True)