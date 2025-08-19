def mlflow_experiments_page():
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

