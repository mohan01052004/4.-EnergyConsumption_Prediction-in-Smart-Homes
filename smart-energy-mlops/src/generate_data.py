"""
Data generation script for smart energy consumption dataset.
Creates synthetic smart home energy data with realistic patterns.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os


def generate_synthetic_energy_data(
    n_days=365,
    n_homes=10,
    start_date='2023-01-01',
    output_path='data/raw/energy_data.csv'
):
    """
    Generate synthetic smart home energy consumption dataset.
    
    Parameters:
    -----------
    n_days : int
        Number of days of data to generate
    n_homes : int
        Number of smart homes
    start_date : str
        Start date in 'YYYY-MM-DD' format
    output_path : str
        Path to save the CSV file
    """
    # Create date range with hourly intervals
    start = datetime.strptime(start_date, '%Y-%m-%d')
    dates = pd.date_range(start=start, periods=n_days * 24, freq='h')
    
    # Initialize lists to store data
    data = []
    
    # Generate data for each home
    for home_id in range(1, n_homes + 1):
        np.random.seed(home_id)  # For reproducibility
        
        for timestamp in dates:
            # Extract time features
            hour = timestamp.hour
            day_of_week = timestamp.weekday()  # 0=Monday, 6=Sunday
            day_of_year = timestamp.timetuple().tm_yday
            month = timestamp.month
            
            # Base energy consumption (varies by home)
            base_consumption = np.random.uniform(0.5, 2.0)
            
            # Daily pattern (higher during day, lower at night)
            daily_pattern = 1.0 + 0.5 * np.sin(2 * np.pi * (hour - 6) / 24)
            
            # Weekly pattern (higher on weekends)
            weekly_pattern = 1.2 if day_of_week >= 5 else 1.0
            
            # Seasonal pattern (higher in summer and winter)
            seasonal_pattern = 1.0 + 0.3 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
            
            # Temperature (affects energy consumption - AC in summer, heating in winter)
            temperature = 20 + 10 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + np.random.normal(0, 3)
            
            # Humidity
            humidity = 50 + 20 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + np.random.normal(0, 10)
            humidity = np.clip(humidity, 20, 90)
            
            # Calculate energy consumption
            # Higher temperature increases consumption (AC/heating)
            temp_factor = 1.0 + 0.1 * abs(temperature - 20) / 10
            
            energy_consumption = (
                base_consumption *
                daily_pattern *
                weekly_pattern *
                seasonal_pattern *
                temp_factor
            )
            
            # Add random noise
            energy_consumption += np.random.normal(0, 0.1 * energy_consumption)
            energy_consumption = max(0, energy_consumption)  # Ensure non-negative
            
            # Number of occupants (affects energy usage)
            n_occupants = np.random.choice([1, 2, 3, 4], p=[0.2, 0.4, 0.3, 0.1])
            occupancy_factor = 1.0 + 0.1 * (n_occupants - 1)
            energy_consumption *= occupancy_factor
            
            # Appliance usage (random spikes)
            if np.random.random() < 0.1:  # 10% chance of high appliance usage
                energy_consumption *= np.random.uniform(1.5, 2.5)
            
            # Create row
            row = {
                'timestamp': timestamp,
                'home_id': f'home_{home_id:03d}',
                'energy_consumption_kwh': round(energy_consumption, 3),
                'temperature_c': round(temperature, 1),
                'humidity_percent': round(humidity, 1),
                'hour': hour,
                'day_of_week': day_of_week,
                'day_of_year': day_of_year,
                'month': month,
                'n_occupants': n_occupants,
                'is_weekend': 1 if day_of_week >= 5 else 0
            }
            
            data.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df):,} records for {n_homes} homes")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Saved to: {output_path}")
    print(f"\nDataset shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nDataset statistics:")
    print(df.describe())
    
    return df


if __name__ == '__main__':
    # Generate dataset
    df = generate_synthetic_energy_data(
        n_days=365,
        n_homes=10,
        start_date='2023-01-01',
        output_path='data/raw/energy_data.csv'
    )
