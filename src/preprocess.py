import pandas as pd
import numpy as np

def load_and_clean_data(filepath):
    """
    Loads the CSV, cleans columns, and aggregates data.
    """
    df = pd.read_csv(filepath)
    
    # Parse Date
    df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True)
    
    # Clean Total (remove commas, spaces)
    if df['Total'].dtype == 'object':
        df['Total'] = df['Total'].str.replace(',', '').str.strip()
    
    df['Total'] = pd.to_numeric(df['Total'], errors='coerce').fillna(0)
    
    # Ensure categorical consistency
    df['State'] = df['State'].astype(str)
    
    # Aggregate by State and Date (summing up any duplicates if any)
    df = df.groupby(['State', 'Date'])['Total'].sum().reset_index()
    
    # Sort for time series consistency
    df = df.sort_values(['State', 'Date'])
    
    return df

def handle_missing_dates(df):
    """
    Ensures all states have a continuous weekly range.
    """
    states = df['State'].unique()
    all_dates = pd.date_range(start=df['Date'].min(), end=df['Date'].max(), freq='W-SUN')
    
    # Create a full grid
    full_grid = pd.MultiIndex.from_product([states, all_dates], names=['State', 'Date']).to_frame(index=False)
    
    # Merge and fill missing with 0
    df = pd.merge(full_grid, df, on=['State', 'Date'], how='left').fillna(0)
    return df.sort_values(['State', 'Date'])
