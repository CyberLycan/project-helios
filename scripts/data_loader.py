"""
Data Loader Module for Time-Series Forecasting Pipeline
Handles CSV loading, preprocessing, scaling, and train/test splitting
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Tuple, Optional, Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Loads and preprocesses time-series datasets for forecasting"""
    
    def __init__(self, datasets_dir: str = "../datasets", scaler_type: str = "minmax"):
        """
        Initialize DataLoader
        
        Args:
            datasets_dir: Path to datasets directory
            scaler_type: Type of scaler to use ('minmax' or 'standard')
        """
        self.datasets_dir = datasets_dir
        self.scaler_type = scaler_type
        self.scaler = MinMaxScaler() if scaler_type == "minmax" else StandardScaler()
        self.feature_scaler = MinMaxScaler() if scaler_type == "minmax" else StandardScaler()
        
    def load_dataset(self, dataset_path: str) -> Optional[pd.DataFrame]:
        """
        Load CSV file from dataset path
        
        Args:
            dataset_path: Path to CSV file
            
        Returns:
            DataFrame or None if loading fails
        """
        try:
            # Try different timestamp parsing strategies
            df = pd.read_csv(dataset_path, low_memory=False)
            
            # Identify timestamp column
            timestamp_col = None
            for col in df.columns:
                if 'time' in col.lower() or 'date' in col.lower() or 'timestamp' in col.lower():
                    timestamp_col = col
                    break
            
            if timestamp_col:
                # Try to parse timestamp
                try:
                    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors='coerce')
                except:
                    logger.warning(f"Could not parse timestamp column {timestamp_col}")
            
            logger.info(f"Loaded dataset: {dataset_path}, shape: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading dataset {dataset_path}: {str(e)}")
            return None
    
    def handle_missing_values(self, df: pd.DataFrame, method: str = "interpolate") -> pd.DataFrame:
        """
        Handle missing values in dataframe
        
        Args:
            df: Input dataframe
            method: Method to handle missing values ('interpolate' or 'fill')
            
        Returns:
            Dataframe with missing values handled
        """
        df = df.copy()
        original_shape = df.shape
        
        # First, identify numeric columns only
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) == 0:
            logger.warning(f"No numeric columns found in dataset. Original shape: {original_shape}")
            return df
        
        if method == "interpolate":
            # Interpolate numeric columns only
            df[numeric_cols] = df[numeric_cols].interpolate(method='linear', limit_direction='both', axis=0)
            # Fill any remaining NaN with forward fill then backward fill
            df[numeric_cols] = df[numeric_cols].ffill(axis=0).bfill(axis=0)
        else:
            # Simple forward fill then backward fill for numeric columns only
            df[numeric_cols] = df[numeric_cols].ffill(axis=0).bfill(axis=0)
        
        # Only drop rows where ALL numeric columns are NaN (more lenient)
        # Instead of dropping all rows with any NaN, drop only rows where all numeric values are NaN
        all_numeric_nan = df[numeric_cols].isna().all(axis=1)
        df = df[~all_numeric_nan]
        
        # For remaining NaN in numeric columns, fill with column mean
        for col in numeric_cols:
            if df[col].isna().any():
                mean_val = df[col].mean()
                if pd.isna(mean_val):
                    # If mean is also NaN, fill with 0
                    df[col] = df[col].fillna(0)
                else:
                    df[col] = df[col].fillna(mean_val)
        
        final_shape = df.shape
        if final_shape[0] == 0:
            logger.error(f"All rows were dropped after missing value handling! Original shape: {original_shape}, Final shape: {final_shape}")
            raise ValueError(f"Dataset has no valid rows after preprocessing. Original shape: {original_shape}")
        elif final_shape[0] < original_shape[0] * 0.1:
            logger.warning(f"Warning: {original_shape[0] - final_shape[0]} rows ({100*(1-final_shape[0]/original_shape[0]):.1f}%) were dropped. Original: {original_shape}, Final: {final_shape}")
        
        return df
    
    def identify_target_column(self, df: pd.DataFrame) -> str:
        """
        Identify target column for forecasting
        
        Args:
            df: Input dataframe
            
        Returns:
            Name of target column
        """
        # Common target column names
        target_candidates = ['cpu_usage', 'memory_usage', 'disk_usage', 'value', 'target', 'y']
        
        for candidate in target_candidates:
            if candidate in df.columns:
                # Check if this column has sufficient valid data
                col = df[candidate]
                if pd.api.types.is_numeric_dtype(col):
                    valid_ratio = col.notna().sum() / len(col)
                    if valid_ratio > 0.1:  # At least 10% valid values
                        logger.info(f"Selected target column '{candidate}' with {valid_ratio*100:.1f}% valid values")
                        return candidate
        
        # If no common name found, use first numeric column with sufficient valid data
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        # Exclude columns that look like indices
        numeric_cols = [col for col in numeric_cols if not col.lower().startswith('unnamed')]
        
        # Filter columns by valid data ratio
        valid_cols = []
        for col_name in numeric_cols:
            col = df[col_name]
            valid_ratio = col.notna().sum() / len(col)
            if valid_ratio > 0.1:  # At least 10% valid values
                valid_cols.append((col_name, valid_ratio))
        
        if len(valid_cols) > 0:
            # Sort by valid ratio (descending) and return the best one
            valid_cols.sort(key=lambda x: x[1], reverse=True)
            selected_col = valid_cols[0][0]
            valid_ratio = valid_cols[0][1]
            logger.info(f"Selected target column '{selected_col}' with {valid_ratio*100:.1f}% valid values")
            return selected_col
        
        raise ValueError(f"No suitable target column found in dataset. Checked {len(numeric_cols)} numeric columns, but none have sufficient valid data (>10%)")
    
    def prepare_data(
        self, 
        df: pd.DataFrame, 
        target_col: Optional[str] = None,
        test_size: float = 0.2,
        lookback: int = 1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
        """
        Prepare data for model training
        
        Args:
            df: Input dataframe
            target_col: Target column name (auto-detected if None)
            test_size: Proportion of data for testing
            lookback: Number of timesteps to look back (for LSTM)
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test, metadata)
        """
        original_shape = df.shape
        logger.info(f"Preparing data. Original shape: {original_shape}")
        
        # Handle missing values
        df = self.handle_missing_values(df)
        logger.info(f"After missing value handling. Shape: {df.shape}")
        
        # Validate we have data
        if df.empty:
            raise ValueError(f"DataFrame is empty after preprocessing. Original shape: {original_shape}")
        
        if len(df) < 10:
            raise ValueError(f"Insufficient data after preprocessing: {len(df)} rows (minimum 10 required). Original shape: {original_shape}")
        
        # Identify target column
        if target_col is None:
            target_col = self.identify_target_column(df)
        
        logger.info(f"Target column identified: {target_col}")
        
        # Validate target column exists and has valid data
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset. Available columns: {list(df.columns)[:10]}")
        
        # Get numeric columns (features)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Validate target column is numeric
        if target_col not in numeric_cols:
            raise ValueError(f"Target column '{target_col}' is not numeric. Available numeric columns: {numeric_cols[:10]}")
        
        # Ensure target column has valid (non-NaN) values
        target_valid = df[target_col].notna()
        if target_valid.sum() == 0:
            raise ValueError(f"Target column '{target_col}' has no valid (non-NaN) values")
        
        # Drop rows where target is NaN (critical - we need target values)
        df = df[target_valid].copy()
        logger.info(f"After removing rows with NaN target. Shape: {df.shape}")
        
        # Validate we still have data after dropping target NaN rows
        if df.empty:
            raise ValueError(f"DataFrame is empty after removing rows with NaN target. Target column: {target_col}")
        
        if len(df) < 10:
            raise ValueError(f"Insufficient data after removing NaN target rows: {len(df)} rows (minimum 10 required)")
        
        # Separate features and target
        feature_cols = [col for col in numeric_cols if col != target_col]
        
        if len(feature_cols) == 0:
            # If no features, use target as feature (univariate)
            logger.warning(f"No feature columns found. Using target column '{target_col}' as both feature and target (univariate).")
            feature_cols = [target_col]
        
        logger.info(f"Feature columns: {len(feature_cols)} columns - {feature_cols[:5]}{'...' if len(feature_cols) > 5 else ''}")
        
        # Extract features and target - ensure no NaN in target
        X = df[feature_cols].values
        y = df[target_col].values
        
        # Final validation: ensure target has no NaN
        if np.isnan(y).any():
            # Fill any remaining NaN in target with forward/backward fill
            y_series = pd.Series(y)
            nan_count_before = y_series.isna().sum()
            y_series = y_series.ffill().bfill().fillna(0)
            y = y_series.values
            logger.warning(f"Filled {nan_count_before} NaN values in target column")
        
        # Validate extracted data
        if len(X) == 0 or len(y) == 0:
            raise ValueError(f"Empty arrays after extraction. X shape: {X.shape}, y shape: {y.shape}")
        
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"Mismatch between X and y sizes: X={X.shape[0]}, y={y.shape[0]}")
        
        # Split train/test
        split_idx = int(len(X) * (1 - test_size))
        
        # Ensure we have at least some data in both train and test
        if split_idx == 0:
            split_idx = max(1, len(X) - 1)
        elif split_idx == len(X):
            split_idx = max(1, len(X) - 1)
        
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Validate train/test splits
        if len(X_train) == 0:
            raise ValueError(f"Training set is empty after split. Total samples: {len(X)}, Split index: {split_idx}")
        
        if len(X_test) == 0:
            logger.warning(f"Test set is empty after split. Using last sample as test.")
            X_test = X[-1:].reshape(1, -1)
            y_test = y[-1:]
            X_train = X[:-1]
            y_train = y[:-1]
        
        logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
        
        # Scale features
        if X_train.shape[0] == 0:
            raise ValueError(f"Cannot scale empty training set. X_train shape: {X_train.shape}")
        
        X_train_scaled = self.feature_scaler.fit_transform(X_train)
        X_test_scaled = self.feature_scaler.transform(X_test)
        
        # Scale target
        if len(y_train) == 0:
            raise ValueError(f"Cannot scale empty target. y_train shape: {y_train.shape}")
        
        y_train_scaled = self.scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
        y_test_scaled = self.scaler.transform(y_test.reshape(-1, 1)).flatten()
        
        metadata = {
            'target_col': target_col,
            'feature_cols': feature_cols,
            'scaler': self.scaler,
            'feature_scaler': self.feature_scaler,
            'original_y_train': y_train,
            'original_y_test': y_test
        }
        
        return X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled, metadata
    
    def prepare_lstm_data(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        lookback: int = 10
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Reshape data for LSTM (3D format: samples, timesteps, features)
        
        Args:
            X_train: Training features
            X_test: Testing features
            y_train: Training target
            y_test: Testing target
            lookback: Number of timesteps to look back
            
        Returns:
            Reshaped arrays for LSTM
        """
        def create_sequences(X, y, lookback):
            X_seq, y_seq = [], []
            for i in range(lookback, len(X)):
                X_seq.append(X[i-lookback:i])
                y_seq.append(y[i])
            return np.array(X_seq), np.array(y_seq)
        
        X_train_lstm, y_train_lstm = create_sequences(X_train, y_train, lookback)
        X_test_lstm, y_test_lstm = create_sequences(X_test, y_test, lookback)
        
        return X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm
    
    def get_all_datasets(self) -> List[Tuple[str, str]]:
        """
        Get all dataset files from datasets directory
        
        Returns:
            List of tuples (dataset_folder, dataset_file_path)
        """
        datasets = []
        
        if not os.path.exists(self.datasets_dir):
            logger.warning(f"Datasets directory not found: {self.datasets_dir}")
            return datasets
        
        for folder in os.listdir(self.datasets_dir):
            folder_path = os.path.join(self.datasets_dir, folder)
            if os.path.isdir(folder_path):
                for file in os.listdir(folder_path):
                    if file.endswith('.csv'):
                        file_path = os.path.join(folder_path, file)
                        datasets.append((folder, file_path))
        
        return datasets
