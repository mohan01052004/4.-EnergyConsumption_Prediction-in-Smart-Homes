"""
Model training script for smart energy consumption prediction.
Trains a RandomForestRegressor and saves the model and metrics.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import os
import joblib
import mlflow
import mlflow.sklearn


def load_processed_data(
    X_train_path='data/processed/X_train.csv',
    y_train_path='data/processed/y_train.csv'
):
    """
    Load preprocessed training data.
    
    Parameters:
    -----------
    X_train_path : str
        Path to training features CSV
    y_train_path : str
        Path to training target CSV
    
    Returns:
    --------
    tuple
        (X_train, y_train) as pandas DataFrames/Series
    """
    print("Loading preprocessed training data...")
    X_train = pd.read_csv(X_train_path)
    y_train = pd.read_csv(y_train_path).squeeze()  # Convert to Series
    
    print(f"Training features shape: {X_train.shape}")
    print(f"Training target shape: {y_train.shape}")
    
    return X_train, y_train


def train_model(X_train, y_train, n_estimators=100, max_depth=None, random_state=42):
    """
    Train a RandomForestRegressor model.
    
    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training target
    n_estimators : int
        Number of trees in the forest
    max_depth : int or None
        Maximum depth of the trees
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    RandomForestRegressor
        Trained model
    """
    print("\nTraining RandomForestRegressor...")
    print(f"Parameters: n_estimators={n_estimators}, max_depth={max_depth}, random_state={random_state}")
    
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,  # Use all available cores
        verbose=1
    )
    
    model.fit(X_train, y_train)
    
    print("Model training completed!")
    
    return model


def evaluate_model(model, X_train, y_train):
    """
    Evaluate the model on training data and calculate metrics.
    
    Parameters:
    -----------
    model : RandomForestRegressor
        Trained model
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training target
    
    Returns:
    --------
    dict
        Dictionary containing MAE, RMSE, and R2 scores
    """
    print("\nEvaluating model on training data...")
    
    # Make predictions
    y_pred = model.predict(X_train)
    
    # Calculate metrics
    mae = mean_absolute_error(y_train, y_pred)
    rmse = np.sqrt(mean_squared_error(y_train, y_pred))
    r2 = r2_score(y_train, y_pred)
    
    metrics = {
        'MAE': float(mae),
        'RMSE': float(rmse),
        'R2': float(r2)
    }
    
    print(f"Training Metrics:")
    print(f"  MAE:  {mae:.4f} kWh")
    print(f"  RMSE: {rmse:.4f} kWh")
    print(f"  R2:   {r2:.4f}")
    
    return metrics


def save_model(model, output_path='model/random_forest_model.pkl'):
    """
    Save the trained model to disk.
    
    Parameters:
    -----------
    model : RandomForestRegressor
        Trained model
    output_path : str
        Path to save the model
    """
    print(f"\nSaving model to {output_path}...")
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save model using joblib
    joblib.dump(model, output_path)
    
    print(f"Model saved successfully!")


def save_metrics(metrics, output_path='metrics/train_metrics.json'):
    """
    Save training metrics to JSON file.
    
    Parameters:
    -----------
    metrics : dict
        Dictionary containing metrics
    output_path : str
        Path to save the metrics JSON file
    """
    print(f"\nSaving metrics to {output_path}...")
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save metrics to JSON
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"Metrics saved successfully!")
    print(f"Metrics content:")
    print(json.dumps(metrics, indent=4))


def train_pipeline(
    X_train_path='data/processed/X_train.csv',
    y_train_path='data/processed/y_train.csv',
    model_output_path='model/random_forest_model.pkl',
    metrics_output_path='metrics/train_metrics.json',
    n_estimators=100,
    max_depth=None,
    random_state=42,
    experiment_name='smart_energy_consumption'
):
    """
    Complete training pipeline with MLflow tracking.
    
    Parameters:
    -----------
    X_train_path : str
        Path to training features CSV
    y_train_path : str
        Path to training target CSV
    model_output_path : str
        Path to save the trained model
    metrics_output_path : str
        Path to save the metrics JSON file
    n_estimators : int
        Number of trees in the forest
    max_depth : int or None
        Maximum depth of the trees
    random_state : int
        Random seed for reproducibility
    experiment_name : str
        MLflow experiment name
    
    Returns:
    --------
    tuple
        (model, metrics) - Trained model and metrics dictionary
    """
    print("=" * 60)
    print("MODEL TRAINING PIPELINE")
    print("=" * 60)
    
    # Set MLflow experiment
    mlflow.set_experiment(experiment_name)
    
    # Start MLflow run
    with mlflow.start_run(run_name='random_forest_training'):
        print(f"\nMLflow tracking:")
        print(f"  Experiment: {experiment_name}")
        print(f"  Run ID: {mlflow.active_run().info.run_id}")
        
        # Load data
        X_train, y_train = load_processed_data(X_train_path, y_train_path)
        
        # Log data info as parameters
        mlflow.log_param("n_samples", len(X_train))
        mlflow.log_param("n_features", X_train.shape[1])
        
        # Train model
        model = train_model(X_train, y_train, n_estimators=n_estimators, 
                           max_depth=max_depth, random_state=random_state)
        
        # Log model hyperparameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth if max_depth is not None else "None")
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("model_type", "RandomForestRegressor")
        
        # Evaluate model
        metrics = evaluate_model(model, X_train, y_train)
        
        # Log training metrics
        mlflow.log_metric("train_MAE", metrics['MAE'])
        mlflow.log_metric("train_RMSE", metrics['RMSE'])
        mlflow.log_metric("train_R2", metrics['R2'])
        
        # Save model
        save_model(model, model_output_path)
        
        # Log model artifact
        mlflow.sklearn.log_model(model, "model")
        
        # Save metrics
        save_metrics(metrics, metrics_output_path)
        
        # Log metrics file as artifact
        mlflow.log_artifact(metrics_output_path, "metrics")
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE!")
        print("=" * 60)
        print(f"MLflow run completed. View at: mlflow ui")
    
    return model, metrics


if __name__ == '__main__':
    # Run training pipeline
    model, metrics = train_pipeline(
        X_train_path='data/processed/X_train.csv',
        y_train_path='data/processed/y_train.csv',
        model_output_path='model/random_forest_model.pkl',
        metrics_output_path='metrics/train_metrics.json',
        n_estimators=100,
        max_depth=None,
        random_state=42
    )
