import streamlit as st
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             explained_variance_score, median_absolute_error, mean_squared_log_error)
import numpy as np
import time
import pickle
import joblib
import optuna
import matplotlib.pyplot as plt

# Set page configuration
st.set_page_config(
    page_title="Ultimate XGBoost Regression Trainer",
    page_icon="⚙️",
    layout="wide"
)

# --- Plotting Function ---
def generate_plots(y_test, y_pred):
    """Generates and returns figures for Predicted vs. Actual and Residuals."""
    plt.style.use('seaborn-v0_8-whitegrid')
    
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    ax1.scatter(y_test, y_pred, alpha=0.6, edgecolors='k')
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax1.set_xlabel('Actual Values')
    ax1.set_ylabel('Predicted Values')
    ax1.set_title('Predicted vs. Actual Values')
    
    residuals = y_test - y_pred
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    ax2.scatter(y_pred, residuals, alpha=0.6, edgecolors='k')
    ax2.hlines(0, y_pred.min(), y_pred.max(), colors='r', linestyles='--', lw=2)
    ax2.set_xlabel('Predicted Values')
    ax2.set_ylabel('Residuals (Actual - Predicted)')
    ax2.set_title('Residuals vs. Predicted Values')
    
    return fig1, fig2

# --- Model Training and Evaluation ---
def train_and_evaluate(df, target_column, params, test_size, accuracy_tolerance):
    """Trains a model with given params and returns artifacts."""
    params_cleaned = {k: v for k, v in params.items() if v != ''}
    
    original_features = [col for col in df.columns if col != target_column]
    X = df[original_features]
    y = df[target_column]

    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    
    if categorical_cols:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=float)
    
    final_feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=params_cleaned.get('seed', 42))

    model = xgb.XGBRegressor(**params_cleaned)
    start_time = time.time()
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    training_time = time.time() - start_time
    
    y_pred = model.predict(X_test)

    # --- NEW: Calculate Custom Accuracy ---
    # Avoid division by zero by adding a small epsilon where y_test is zero
    y_test_safe = np.where(y_test == 0, 1e-9, y_test)
    within_tolerance = np.abs((y_test - y_pred) / y_test_safe) <= (accuracy_tolerance / 100)
    custom_accuracy = np.mean(within_tolerance) * 100

    metrics = {
        "Custom Accuracy (%)": custom_accuracy,
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "MAE": mean_absolute_error(y_test, y_pred),
        "R² Score": r2_score(y_test, y_pred),
        "Explained Variance": explained_variance_score(y_test, y_pred),
        "Median Absolute Error": median_absolute_error(y_test, y_pred),
        "Mean Squared Log Error": mean_squared_log_error(y_test, y_pred) if (y_test >= 0).all() and (y_pred >= 0).all() else "N/A",
        "Training Time (s)": training_time
    }
    
    plot1, plot2 = generate_plots(y_test, y_pred)

    artifacts = {
        "model": model, "metrics": metrics, "plots": (plot1, plot2),
        "final_feature_names": final_feature_names, "original_features": original_features,
        "categorical_cols": categorical_cols, "numeric_cols": numeric_cols, "target_column": target_column
    }
    return artifacts

# --- Optuna Objective Function ---
def objective(trial, df, target_column, test_size):
    """Objective function for Optuna hyperparameter optimization."""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    if X.select_dtypes(include=['object', 'category']).columns.any():
        X = pd.get_dummies(X, drop_first=True, dtype=float)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    param = {
        'objective': 'reg:squarederror',
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000, step=100),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'gamma': trial.suggest_float('gamma', 0.0, 5.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 10.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 10.0),
        'booster': 'gbtree', 'n_jobs': -1, 'seed': 42
    }
    model = xgb.XGBRegressor(**param)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    return rmse

# --- PAGE CONTENT ---
st.title("⚙️ Page 2: Ultimate XGBoost Regression Trainer")

if 'df_processed' not in st.session_state or st.session_state['df_processed'].empty:
    st.warning("No data found. Please go to the `1_Data_Upload` page first.")
    st.stop()

df = st.session_state['df_processed']
st.markdown("Configure, train, and evaluate your XGBoost model with an exhaustive set of parameters.")

# --- 1. Training Mode and Basic Setup ---
st.header("1. Choose Training Mode and Setup")
tuning_mode = st.radio("Select Tuning Mode:", ("Manual Parameters", "Automatic Tuning (Optuna)"), horizontal=True)

col_target, col_split, col_acc = st.columns(3)
with col_target:
    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
    target_column = st.selectbox("Select the target variable:", options=numeric_columns, index=len(numeric_columns) - 1)
with col_split:
    test_size = st.slider("Test Set Size:", 0.1, 0.5, 0.2, 0.05)
with col_acc:
    # --- NEW: Accuracy Tolerance Slider ---
    accuracy_tolerance = st.slider(
        "Accuracy Tolerance (%)", 
        min_value=1.0, max_value=50.0, value=10.0, step=1.0,
        help="Define a prediction as 'accurate' if it's within this percentage of the true value."
    )


params = {}
if tuning_mode == "Manual Parameters":
    st.header("2. Configure XGBoost Hyperparameters")
    
    with st.expander("General Parameters", expanded=True):
        c1, c2, c3 = st.columns(3)
        params['booster'] = c1.selectbox("Booster", ['gbtree', 'gblinear', 'dart'], help="Which booster to use.")
        params['verbosity'] = c2.selectbox("Verbosity", [0, 1, 2, 3], index=1, help="0:silent, 1:warning, 2:info, 3:debug.")
        params['n_jobs'] = c3.slider("Nthread / n_jobs", -1, 16, -1, 1, help="-1 uses all available CPU threads.")
        params['seed'] = c1.number_input("seed / random_state", value=42, help="Seed for reproducibility.")
        params['disable_default_eval_metric'] = c2.toggle("disable_default_eval_metric", value=False, help="Flag to disable default metric.")
        params['process_type'] = c3.selectbox("process_type", ['default', 'update'], help="Boosting process to run.")

    with st.expander("Learning Task Parameters"):
        c1, c2, c3 = st.columns(3)
        params['objective'] = c1.selectbox("Objective", ['reg:squarederror', 'reg:squaredlogerror', 'reg:pseudohubererror'], help="Learning task and objective function.")
        params['eval_metric'] = c2.selectbox("Eval_metric", ['rmse', 'mae', 'rmsle', 'logloss', 'mape'], help="Metric used for validation.")
        params['base_score'] = c3.number_input("base_score", value=0.5, help="Initial prediction score of all instances.")
        
    if params['booster'] != 'gblinear':
        with st.expander("Tree Booster Parameters (for 'gbtree' and 'dart')"):
            st.subheader("Core Tree Parameters")
            c1, c2, c3, c4 = st.columns(4)
            params['n_estimators'] = c1.slider("n_estimators", 50, 2000, 100, 50, help="Number of boosting rounds.")
            params['learning_rate'] = c2.slider("learning_rate / eta", 0.01, 1.0, 0.1, 0.01, help="Step size shrinkage.")
            params['gamma'] = c3.slider("gamma", 0.0, 10.0, 0.0, 0.1, help="Minimum loss reduction for a split.")
            params['max_depth'] = c4.slider("max_depth", 0, 20, 6, 1, help="Maximum depth of a tree. 0 means no limit.")
            
            st.subheader("Sampling Parameters")
            c1, c2, c3, c4 = st.columns(4)
            params['subsample'] = c1.slider("subsample", 0.1, 1.0, 1.0, 0.1, help="Fraction of observations to be randomly sampled for each tree.")
            params['colsample_bytree'] = c2.slider("colsample_bytree", 0.1, 1.0, 1.0, 0.1, help="Fraction of columns to be randomly sampled for each tree.")
            params['colsample_bylevel'] = c3.slider("colsample_bylevel", 0.1, 1.0, 1.0, 0.1, help="Subsample ratio of columns for each level.")
            params['colsample_bynode'] = c4.slider("colsample_bynode", 0.1, 1.0, 1.0, 0.1, help="Subsample ratio of columns for each node.")
            
            st.subheader("Regularization and Weighting")
            c1, c2, c3, c4 = st.columns(4)
            params['reg_alpha'] = c1.number_input("alpha / L1 regularization", 0.0, 10.0, 0.0, 0.1, help="L1 regularization term on weights.")
            params['reg_lambda'] = c2.number_input("lambda / L2 regularization", 0.0, 10.0, 1.0, 0.1, help="L2 regularization term on weights.")
            params['min_child_weight'] = c3.number_input("min_child_weight", value=1.0, min_value=0.0, help="Minimum sum of instance weight needed in a child.")
            params['scale_pos_weight'] = c4.number_input("scale_pos_weight", value=1.0, min_value=0.0, help="Control the balance of positive and negative weights.")

            st.subheader("Advanced Tree Controls")
            c1, c2, c3 = st.columns(3)
            params['tree_method'] = c1.selectbox("tree_method", ['auto', 'exact', 'approx', 'hist', 'gpu_hist'], help="The tree construction algorithm.")
            params['max_leaves'] = c2.number_input("max_leaves", value=0, min_value=0, help="Maximum number of nodes to be added. 0 means no limit.")
            params['max_delta_step'] = c3.number_input("maximum_delta_step", value=0.0, min_value=0.0, help="Maximum delta step we allow each tree's weight estimation to be.")
            params['updater'] = c1.text_input("updater", value="grow_colmaker,prune", help="A comma-separated string defining the sequence of tree updaters.")
            params['refresh_leaf'] = c2.toggle("refresh_leaf", value=True, help="Update leaf values when `process_type` is 'update'.")
            
            if params['tree_method'] == 'hist':
                c1, c2 = st.columns(2)
                params['grow_policy'] = c1.selectbox("grow_policy", ['depthwise', 'lossguide'], help="Controls how new nodes are added to the tree.")
                params['max_bin'] = c2.number_input("max_bin", value=256, min_value=2, help="Maximum number of discrete bins to bucket continuous features.")
            
            st.subheader("Constraints and Feature Controls")
            c1, c2 = st.columns(2)
            params['monotone_constraints'] = c1.text_input("monotone_constraints", help="E.g., '(1,-1,0)' for increasing, decreasing, no constraint.")
            params['interaction_constraints'] = c2.text_input("interaction_constraints", help="Specify allowed interactions. E.g., '[[0, 1], [2, 3]]'")
            
    if params.get('booster') == 'dart':
        with st.expander("DART Booster Specific Parameters"):
            c1, c2, c3, c4 = st.columns(4)
            params['sample_type'] = c1.selectbox("sample_type", ['uniform', 'weighted'])
            params['normalize_type'] = c2.selectbox("normalize_type", ['tree', 'forest'])
            params['rate_drop'] = c3.slider("rate_drop", 0.0, 1.0, 0.5, 0.1)
            params['skip_drop'] = c4.slider("skip_drop", 0.0, 1.0, 0.5, 0.1)
    
    if params.get('booster') == 'gblinear':
        with st.expander("Linear Booster ('gblinear') Specific Parameters"):
            c1, c2 = st.columns(2)
            params['lambda_bias'] = c1.number_input("lambda_bias", value=0.0, min_value=0.0, help="L2 regularization term on bias.")
            params['feature_selector'] = c2.selectbox("feature_selector", ['cyclic', 'shuffle', 'random', 'greedy', 'thrifty'], help="Feature selection and ordering method.")

    with st.expander("GPU Parameters"):
        c1, c2 = st.columns(2)
        params['gpu_id'] = c1.number_input("gpu_id", value=0, min_value=0, help="Device ordinal.")
        params['predictor'] = c2.selectbox("predictor", ['auto', 'cpu_predictor', 'gpu_predictor'], help="Force prediction to run on CPU or GPU.")

else: # Automatic Tuning
    st.header("2. Configure Automatic Tuning (Optuna)")
    st.info("Optuna will search for the best combination of hyperparameters. This may take some time.")
    c1, c2 = st.columns(2)
    n_trials = c1.number_input("Number of Trials", min_value=10, max_value=500, value=50, step=10)
    timeout = c2.number_input("Timeout (seconds)", min_value=60, value=300, step=60)

# --- 3. Training and Evaluation ---
st.header("3. Train the Model")
if st.button("🚀 Train XGBoost Model", type="primary"):
    
    if tuning_mode == "Automatic Tuning (Optuna)":
        with st.spinner(f"Running Optuna optimization for {n_trials} trials (max {timeout}s)..."):
            try:
                study = optuna.create_study(direction='minimize')
                study.optimize(lambda trial: objective(trial, df, target_column, test_size), n_trials=n_trials, timeout=timeout)
                st.session_state['best_params'] = study.best_params
                st.success("Optimization finished! Found best parameters.")
                params = study.best_params
            except Exception as e:
                st.error(f"An error occurred during optimization: {e}")
                st.stop()

    with st.spinner("Training final model..."):
        try:
            # --- PASS THE NEW TOLERANCE PARAMETER ---
            artifacts = train_and_evaluate(df.copy(), target_column, params, test_size, accuracy_tolerance)
            for key, value in artifacts.items():
                st.session_state[key] = value
            st.success("Model training and evaluation completed!")
        except Exception as e:
            st.error(f"An error occurred during final training: {e}")
            st.stop()

# --- 4. Display Results ---
if 'metrics' in st.session_state:
    st.header("4. Model Evaluation Results")
    
    results_tabs = st.tabs(["📊 Metrics", "📈 Performance Plots", "⚙️ Hyperparameters Used"])

    with results_tabs[0]: # Metrics
        metrics = st.session_state['metrics']
        st.subheader("Key Performance Indicators")
        
        # --- NEW: Display Custom Accuracy ---
        c1, c2, c3 = st.columns(3)
        c1.metric("Custom Accuracy (%)", f"{metrics['Custom Accuracy (%)']:.2f}%")
        c2.metric("R² Score", f"{metrics['R² Score']:.4f}")
        c3.metric("RMSE", f"{metrics['RMSE']:.4f}")
        
        st.caption(f"Custom Accuracy: The percentage of predictions within ±{accuracy_tolerance}% of the actual value.")
        st.divider()

        c4, c5, c6 = st.columns(3)
        c4.metric("MAE", f"{metrics['MAE']:.4f}")
        c5.metric("Explained Variance", f"{metrics['Explained Variance']:.4f}")
        c6.metric("Median Absolute Error", f"{metrics['Median Absolute Error']:.4f}")
        
        msle_val = metrics['Mean Squared Log Error']
        st.metric("Mean Squared Log Error", f"{msle_val:.4f}" if isinstance(msle_val, float) else "N/A")
        st.info(f"Model training took {metrics['Training Time (s)']:.2f} seconds.")

    with results_tabs[1]: # Plots
        st.subheader("Regression Performance Plots")
        plot1, plot2 = st.session_state['plots']
        c1, c2 = st.columns(2)
        c1.pyplot(plot1)
        c2.pyplot(plot2)
        
        if 'model' in st.session_state:
            st.subheader("Feature Importance")
            importance_df = pd.DataFrame({
                'Feature': st.session_state['final_feature_names'],
                'Importance': st.session_state['model'].feature_importances_
            }).sort_values(by='Importance', ascending=False).head(20)
            st.bar_chart(importance_df.set_index('Feature'))

    with results_tabs[2]: # Hyperparameters
        st.subheader("Final Hyperparameters Used for Training")
        final_params = st.session_state['model'].get_params()
        if 'best_params' in st.session_state and tuning_mode == "Automatic Tuning (Optuna)":
            st.info("These are the best parameters found by Optuna.")
            st.json(st.session_state['best_params'])
        else:
            st.info("These are the parameters you set manually.")
            st.json({k: v for k, v in params.items() if v is not None and v != ''})
            
    # --- 5. Download Model ---
    st.header("5. Download Trained Model")
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="📥 Download Model (.pkl)", data=pickle.dumps(st.session_state['model']),
            file_name="xgb_model.pkl", mime="application/octet-stream"
        )
    with dl_col2:
        with open("xgb_model.joblib", "wb") as f:
            joblib.dump(st.session_state['model'], f)
        with open("xgb_model.joblib", "rb") as f:
            st.download_button(
                label="📥 Download Model (.joblib)", data=f,
                file_name="xgb_model.joblib", mime="application/octet-stream"
            )

    st.success("You can now proceed to the **3_Inference** page to make predictions with this trained model.")