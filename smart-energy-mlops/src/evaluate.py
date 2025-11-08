"""
Model evaluation script for smart energy consumption prediction.
Loads saved model, evaluates on test data, saves metrics, and generates plots.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn


def load_model(model_path='model/random_forest_model.pkl'):
    """
    Load the trained model from disk.
    
    Parameters:
    -----------
    model_path : str
        Path to the saved model file
    
    Returns:
    --------
    Trained model
    """
    print(f"Loading model from {model_path}...")
    model = joblib.load(model_path)
    print(f"Model loaded successfully!")
    print(f"Model type: {type(model).__name__}")
    return model


def load_test_data(test_path='data/processed/test.csv'):
    """
    Load test data from CSV.
    
    Parameters:
    -----------
    test_path : str
        Path to the test CSV file
    
    Returns:
    --------
    tuple
        (X_test, y_test) - Features and target
    """
    print(f"\nLoading test data from {test_path}...")
    df = pd.read_csv(test_path)
    
    # Separate features and target
    target_col = 'energy_consumption_kwh'
    X_test = df.drop(columns=[target_col])
    y_test = df[target_col]
    
    print(f"Test features shape: {X_test.shape}")
    print(f"Test target shape: {y_test.shape}")
    
    return X_test, y_test


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model on test data and calculate metrics.
    
    Parameters:
    -----------
    model : Trained model
        Trained model
    X_test : pd.DataFrame
        Test features
    y_test : pd.Series
        Test target
    
    Returns:
    --------
    tuple
        (y_pred, metrics) - Predictions and metrics dictionary
    """
    print("\nEvaluating model on test data...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    metrics = {
        'MAE': float(mae),
        'RMSE': float(rmse),
        'R2': float(r2)
    }
    
    print(f"Test Metrics:")
    print(f"  MAE:  {mae:.4f} kWh")
    print(f"  RMSE: {rmse:.4f} kWh")
    print(f"  R2:   {r2:.4f}")
    
    return y_pred, metrics


def save_metrics(metrics, output_path='metrics/test_metrics.json'):
    """
    Save evaluation metrics to JSON file.
    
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


def plot_feature_importance(model, X_test, output_path='plots/feature_importance.png'):
    """
    Plot feature importance from the RandomForest model.
    
    Parameters:
    -----------
    model : RandomForestRegressor
        Trained model
    X_test : pd.DataFrame
        Test features (for feature names)
    output_path : str
        Path to save the plot
    """
    print(f"\nGenerating feature importance plot...")
    
    # Get feature importances
    importances = model.feature_importances_
    feature_names = X_test.columns
    
    # Create DataFrame for easier sorting
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    # Create plot
    plt.figure(figsize=(12, 8))
    sns.barplot(data=importance_df, x='importance', y='feature', hue='feature', palette='viridis', legend=False)
    plt.xlabel('Feature Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title('Random Forest Feature Importance', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save plot
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Feature importance plot saved to {output_path}")


def plot_predictions_vs_actual(y_test, y_pred, output_path='plots/predictions_vs_actual.png'):
    """
    Plot predictions vs actual values.
    
    Parameters:
    -----------
    y_test : pd.Series or np.array
        Actual values
    y_pred : np.array
        Predicted values
    output_path : str
        Path to save the plot
    """
    print(f"\nGenerating predictions vs actual plot...")
    
    # Calculate metrics for display
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    # Create plot
    plt.figure(figsize=(10, 8))
    
    # Scatter plot
    plt.scatter(y_test, y_pred, alpha=0.5, s=20)
    
    # Perfect prediction line (y=x)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Energy Consumption (kWh)', fontsize=12)
    plt.ylabel('Predicted Energy Consumption (kWh)', fontsize=12)
    plt.title('Predictions vs Actual Values', fontsize=14, fontweight='bold')
    
    # Add metrics to plot
    textstr = f'MAE: {mae:.4f} kWh\nRMSE: {rmse:.4f} kWh\nR²: {r2:.4f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=11,
             verticalalignment='top', bbox=props)
    
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save plot
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Predictions vs actual plot saved to {output_path}")


def plot_residuals_histogram(y_test, y_pred, output_path='plots/residuals_histogram.png'):
    """
    Plot histogram of residuals (errors).
    
    Parameters:
    -----------
    y_test : pd.Series or np.array
        Actual values
    y_pred : np.array
        Predicted values
    output_path : str
        Path to save the plot
    """
    print(f"\nGenerating residuals histogram plot...")
    
    # Calculate residuals
    residuals = y_test - y_pred
    
    # Create plot
    plt.figure(figsize=(10, 6))
    
    # Histogram
    plt.hist(residuals, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    
    # Add vertical line at zero
    plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    
    # Add mean residual line
    mean_residual = np.mean(residuals)
    plt.axvline(x=mean_residual, color='green', linestyle='--', linewidth=2, 
                label=f'Mean Residual: {mean_residual:.4f}')
    
    plt.xlabel('Residuals (Actual - Predicted) [kWh]', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Residuals', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save plot
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Residuals histogram plot saved to {output_path}")


def evaluate_pipeline(
    model_path='model/random_forest_model.pkl',
    test_path='data/processed/test.csv',
    metrics_output_path='metrics/test_metrics.json',
    plots_dir='plots',
    experiment_name='smart_energy_consumption'
):
    """
    Complete evaluation pipeline with MLflow tracking.
    
    Parameters:
    -----------
    model_path : str
        Path to the saved model file
    test_path : str
        Path to the test CSV file
    metrics_output_path : str
        Path to save the metrics JSON file
    plots_dir : str
        Directory to save plots
    experiment_name : str
        MLflow experiment name
    
    Returns:
    --------
    tuple
        (model, metrics, y_pred) - Model, metrics, and predictions
    """
    print("=" * 60)
    print("MODEL EVALUATION PIPELINE")
    print("=" * 60)
    
    # Set MLflow experiment
    mlflow.set_experiment(experiment_name)
    
    # Start MLflow run
    with mlflow.start_run(run_name='model_evaluation'):
        print(f"\nMLflow tracking:")
        print(f"  Experiment: {experiment_name}")
        print(f"  Run ID: {mlflow.active_run().info.run_id}")
        
        # Load model
        model = load_model(model_path)
        
        # Load test data
        X_test, y_test = load_test_data(test_path)
        
        # Log test data info
        mlflow.log_param("test_n_samples", len(X_test))
        mlflow.log_param("test_n_features", X_test.shape[1])
        
        # Evaluate model
        y_pred, metrics = evaluate_model(model, X_test, y_test)
        
        # Log test metrics
        mlflow.log_metric("test_MAE", metrics['MAE'])
        mlflow.log_metric("test_RMSE", metrics['RMSE'])
        mlflow.log_metric("test_R2", metrics['R2'])
        
        # Save metrics
        save_metrics(metrics, metrics_output_path)
        
        # Log metrics file as artifact
        mlflow.log_artifact(metrics_output_path, "metrics")
        
        # Generate plots
        feature_importance_path = os.path.join(plots_dir, 'feature_importance.png')
        predictions_vs_actual_path = os.path.join(plots_dir, 'predictions_vs_actual.png')
        residuals_histogram_path = os.path.join(plots_dir, 'residuals_histogram.png')
        
        plot_feature_importance(model, X_test, output_path=feature_importance_path)
        plot_predictions_vs_actual(y_test, y_pred, output_path=predictions_vs_actual_path)
        plot_residuals_histogram(y_test, y_pred, output_path=residuals_histogram_path)
        
        # Log plots as artifacts
        mlflow.log_artifact(feature_importance_path, "plots")
        mlflow.log_artifact(predictions_vs_actual_path, "plots")
        mlflow.log_artifact(residuals_histogram_path, "plots")
        
        print("\n" + "=" * 60)
        print("EVALUATION COMPLETE!")
        print("=" * 60)
        print(f"MLflow run completed. View at: mlflow ui")
    
    return model, metrics, y_pred


if __name__ == '__main__':
    # Run evaluation pipeline
    model, metrics, y_pred = evaluate_pipeline(
        model_path='model/random_forest_model.pkl',
        test_path='data/processed/test.csv',
        metrics_output_path='metrics/test_metrics.json',
        plots_dir='plots'
    )
