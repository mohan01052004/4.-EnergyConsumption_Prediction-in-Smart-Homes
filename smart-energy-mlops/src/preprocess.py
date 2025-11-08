"""
Data preprocessing script for smart energy consumption data.
Loads raw CSV, cleans data, encodes categorical features, and splits into train/test sets.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import joblib


def load_data(input_path='data/raw/energy_data.csv'):
    """
    Load raw energy consumption data from CSV.
    
    Parameters:
    -----------
    input_path : str
        Path to the raw CSV file
    
    Returns:
    --------
    pd.DataFrame
        Loaded dataframe
    """
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path, parse_dates=['timestamp'])
    print(f"Loaded {len(df):,} records")
    return df


def clean_data(df):
    """
    Clean the dataset by handling missing values, outliers, and data quality issues.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataframe
    
    Returns:
    --------
    pd.DataFrame
        Cleaned dataframe
    """
    print("\nCleaning data...")
    original_shape = df.shape
    
    # Handle missing values
    print(f"Missing values before cleaning:")
    print(df.isnull().sum())
    
    # Drop rows with missing values in critical columns
    df = df.dropna(subset=['energy_consumption_kwh', 'temperature_c', 'humidity_percent'])
    
    # Fill remaining missing values with median for numerical columns
    numerical_cols = ['temperature_c', 'humidity_percent', 'n_occupants']
    for col in numerical_cols:
        if col in df.columns and df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    
    # Handle outliers in energy consumption (remove values beyond 3 standard deviations)
    mean_energy = df['energy_consumption_kwh'].mean()
    std_energy = df['energy_consumption_kwh'].std()
    lower_bound = mean_energy - 3 * std_energy
    upper_bound = mean_energy + 3 * std_energy
    
    # Keep only values within reasonable bounds (also ensure non-negative)
    df = df[(df['energy_consumption_kwh'] >= 0) & 
            (df['energy_consumption_kwh'] <= upper_bound)]
    
    # Handle outliers in temperature (reasonable range: -20 to 50 Celsius)
    df = df[(df['temperature_c'] >= -20) & (df['temperature_c'] <= 50)]
    
    # Handle outliers in humidity (0-100%)
    df = df[(df['humidity_percent'] >= 0) & (df['humidity_percent'] <= 100)]
    
    # Ensure n_occupants is within reasonable range
    df = df[(df['n_occupants'] >= 1) & (df['n_occupants'] <= 10)]
    
    # Sort by timestamp to ensure chronological order
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    print(f"Removed {original_shape[0] - df.shape[0]:,} rows during cleaning")
    print(f"Final shape: {df.shape}")
    
    return df


def encode_categorical_features(df):
    """
    Encode categorical features using one-hot encoding.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe with categorical features
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with encoded categorical features
    """
    print("\nEncoding categorical features...")
    
    # Identify categorical columns
    categorical_cols = ['home_id']
    
    # Create one-hot encoded features
    df_encoded = pd.get_dummies(df, columns=categorical_cols, prefix=categorical_cols, dtype=int)
    
    print(f"Encoded categorical features: {categorical_cols}")
    print(f"Shape after encoding: {df_encoded.shape}")
    print(f"New columns: {[col for col in df_encoded.columns if col.startswith('home_id_')]}")
    
    return df_encoded


def prepare_features_target(df, target_col='energy_consumption_kwh'):
    """
    Separate features and target variable.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Preprocessed dataframe
    target_col : str
        Name of the target column
    
    Returns:
    --------
    tuple
        (X, y) where X is features and y is target
    """
    print(f"\nPreparing features and target ({target_col})...")
    
    # Drop non-feature columns
    columns_to_drop = ['timestamp', target_col]
    feature_cols = [col for col in df.columns if col not in columns_to_drop]
    
    X = df[feature_cols]
    y = df[target_col]
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Feature columns: {list(X.columns)}")
    
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into train and test sets.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Features
    y : pd.Series
        Target variable
    test_size : float
        Proportion of data to use for testing
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    print(f"\nSplitting data (test_size={test_size})...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True
    )
    
    print(f"Train set: {X_train.shape[0]:,} samples")
    print(f"Test set: {X_test.shape[0]:,} samples")
    
    return X_train, X_test, y_train, y_test


def save_processed_data(X_train, X_test, y_train, y_test, output_dir='data/processed'):
    """
    Save processed train and test datasets to CSV files.
    
    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    X_test : pd.DataFrame
        Test features
    y_train : pd.Series
        Training target
    y_test : pd.Series
        Test target
    output_dir : str
        Directory to save processed data
    """
    print(f"\nSaving processed data to {output_dir}...")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save features and targets separately
    X_train.to_csv(os.path.join(output_dir, 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join(output_dir, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(output_dir, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(output_dir, 'y_test.csv'), index=False)
    
    # Also save combined train and test sets for convenience
    train_df = X_train.copy()
    train_df['energy_consumption_kwh'] = y_train.values
    train_df.to_csv(os.path.join(output_dir, 'train.csv'), index=False)
    
    test_df = X_test.copy()
    test_df['energy_consumption_kwh'] = y_test.values
    test_df.to_csv(os.path.join(output_dir, 'test.csv'), index=False)
    
    print(f"Saved files:")
    print(f"  - {output_dir}/X_train.csv")
    print(f"  - {output_dir}/X_test.csv")
    print(f"  - {output_dir}/y_train.csv")
    print(f"  - {output_dir}/y_test.csv")
    print(f"  - {output_dir}/train.csv")
    print(f"  - {output_dir}/test.csv")


def preprocess_pipeline(
    input_path='data/raw/energy_data.csv',
    output_dir='data/processed',
    test_size=0.2,
    random_state=42
):
    """
    Complete preprocessing pipeline.
    
    Parameters:
    -----------
    input_path : str
        Path to raw CSV file
    output_dir : str
        Directory to save processed data
    test_size : float
        Proportion of data for testing
    random_state : int
        Random seed for reproducibility
    """
    print("=" * 60)
    print("DATA PREPROCESSING PIPELINE")
    print("=" * 60)
    
    # Load data
    df = load_data(input_path)
    
    # Clean data
    df = clean_data(df)
    
    # Encode categorical features
    df = encode_categorical_features(df)
    
    # Prepare features and target
    X, y = prepare_features_target(df)
    
    # Split into train/test
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size, random_state=random_state)
    
    # Save processed data
    save_processed_data(X_train, X_test, y_train, y_test, output_dir)
    
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE!")
    print("=" * 60)
    
    return X_train, X_test, y_train, y_test


if __name__ == '__main__':
    # Run preprocessing pipeline
    X_train, X_test, y_train, y_test = preprocess_pipeline(
        input_path='data/raw/energy_data.csv',
        output_dir='data/processed',
        test_size=0.2,
        random_state=42
    )
