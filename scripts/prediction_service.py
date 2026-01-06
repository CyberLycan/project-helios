"""
Prediction Service for Time-Series Forecasting
Loads trained models and generates predictions on new data
"""

import os
import json
import numpy as np
import pandas as pd
import logging
from typing import Dict, Optional, Tuple
from datetime import datetime

from data_loader import DataLoader
from models.linear_regression_model import LinearRegressionForecaster
from models.arima_model import ARIMAForecaster
from models.lstm_model import LSTMForecaster

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PredictionService:
    """Service for generating predictions from trained models"""
    
    def __init__(self, models_dir: str = "../models"):
        """
        Initialize Prediction Service
        
        Args:
            models_dir: Directory containing trained models
        """
        self.models_dir = models_dir
        self.data_loader = DataLoader()
        self.loaded_models = {}
        
    def load_model(self, dataset_folder: str, dataset_file: str, model_type: str) -> bool:
        """
        Load a trained model
        
        Args:
            dataset_folder: Dataset folder name
            dataset_file: Dataset file name (without extension)
            model_type: Type of model ('linear_regression', 'arima', 'lstm')
            
        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            model_filename = f"{dataset_folder}_{dataset_file}_{model_type}"
            
            if model_type == 'linear_regression':
                model_path = os.path.join(self.models_dir, 'linear_regression', 'models', f"{model_filename}.pkl")
                if not os.path.exists(model_path):
                    logger.warning(f"Model not found: {model_path}")
                    return False
                model = LinearRegressionForecaster()
                model.load(model_path)
                
            elif model_type == 'arima':
                model_path = os.path.join(self.models_dir, 'arima', 'models', f"{model_filename}.pkl")
                if not os.path.exists(model_path):
                    logger.warning(f"Model not found: {model_path}")
                    return False
                model = ARIMAForecaster()
                model.load(model_path)
                
            elif model_type == 'lstm':
                model_path = os.path.join(self.models_dir, 'lstm', 'models', f"{model_filename}.h5")
                if not os.path.exists(model_path):
                    logger.warning(f"Model not found: {model_path}")
                    return False
                model = LSTMForecaster()
                model.load(model_path)
                
            else:
                logger.error(f"Unknown model type: {model_type}")
                return False
            
            # Store loaded model
            model_key = f"{dataset_folder}/{dataset_file}/{model_type}"
            self.loaded_models[model_key] = model
            
            logger.info(f"Loaded model: {model_key}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            return False
    
    def predict(
        self,
        dataset_folder: str,
        dataset_file: str,
        model_type: str,
        data: Optional[pd.DataFrame] = None,
        data_path: Optional[str] = None,
        n_periods: Optional[int] = None
    ) -> Dict:
        """
        Generate predictions using a trained model
        
        Args:
            dataset_folder: Dataset folder name
            dataset_file: Dataset file name (without extension)
            model_type: Type of model ('linear_regression', 'arima', 'lstm')
            data: Input data as DataFrame (optional)
            data_path: Path to input data CSV file (optional)
            n_periods: Number of periods to forecast (for ARIMA)
            
        Returns:
            Dictionary with predictions and metadata
        """
        model_key = f"{dataset_folder}/{dataset_file}/{model_type}"
        
        # Load model if not already loaded
        if model_key not in self.loaded_models:
            if not self.load_model(dataset_folder, dataset_file, model_type):
                return {'error': 'Failed to load model'}
        
        model = self.loaded_models[model_key]
        
        try:
            if model_type == 'linear_regression':
                return self._predict_linear_regression(model, dataset_folder, dataset_file, data, data_path)
            elif model_type == 'arima':
                return self._predict_arima(model, dataset_folder, dataset_file, n_periods, data, data_path)
            elif model_type == 'lstm':
                return self._predict_lstm(model, dataset_folder, dataset_file, data, data_path)
            else:
                return {'error': f'Unknown model type: {model_type}'}
                
        except Exception as e:
            logger.error(f"Error generating predictions: {str(e)}")
            return {'error': str(e)}
    
    def _predict_linear_regression(
        self,
        model: LinearRegressionForecaster,
        dataset_folder: str,
        dataset_file: str,
        data: Optional[pd.DataFrame],
        data_path: Optional[str]
    ) -> Dict:
        """Generate predictions using Linear Regression model"""
        # Load data if path provided
        if data is None and data_path:
            data = self.data_loader.load_dataset(data_path)
        
        if data is None:
            return {'error': 'No data provided'}
        
        # Prepare data
        X_train, X_test, y_train, y_test, metadata = self.data_loader.prepare_data(data, test_size=0.0)
        
        # Generate predictions
        predictions_scaled = model.predict(X_test)
        
        # Inverse transform predictions
        predictions = metadata['scaler'].inverse_transform(
            predictions_scaled.reshape(-1, 1)
        ).flatten()
        
        return {
            'predictions': predictions.tolist(),
            'target_column': metadata['target_col'],
            'model_type': 'linear_regression',
            'dataset': f"{dataset_folder}/{dataset_file}",
            'timestamp': datetime.now().isoformat()
        }
    
    def _predict_arima(
        self,
        model: ARIMAForecaster,
        dataset_folder: str,
        dataset_file: str,
        n_periods: Optional[int],
        data: Optional[pd.DataFrame] = None,
        data_path: Optional[str] = None
    ) -> Dict:
        """Generate predictions using ARIMA model"""
        if n_periods is None:
            n_periods = 10  # Default forecast period
        
        # Generate predictions (these are in scaled space)
        predictions_scaled = model.predict(n_periods=n_periods)
        
        # Try to get scaler from metadata if data is available
        # ARIMA models are trained on scaled data, so we need to inverse transform
        predictions = predictions_scaled
        
        # If we have data, we can get the scaler to inverse transform
        if data_path or data is not None:
            try:
                if data is None:
                    data = self.data_loader.load_dataset(data_path)
                if data is not None:
                    # Prepare data to get scaler metadata
                    _, _, _, _, metadata = self.data_loader.prepare_data(data, test_size=0.0)
                    # Inverse transform predictions
                    predictions = metadata['scaler'].inverse_transform(
                        predictions_scaled.reshape(-1, 1)
                    ).flatten()
            except Exception as e:
                logger.warning(f"Could not inverse transform ARIMA predictions: {str(e)}")
                # Use scaled predictions as fallback
                predictions = predictions_scaled
        
        return {
            'predictions': predictions.tolist() if isinstance(predictions, np.ndarray) else list(predictions),
            'model_type': 'arima',
            'dataset': f"{dataset_folder}/{dataset_file}",
            'n_periods': n_periods,
            'timestamp': datetime.now().isoformat()
        }
    
    def _predict_lstm(
        self,
        model: LSTMForecaster,
        dataset_folder: str,
        dataset_file: str,
        data: Optional[pd.DataFrame],
        data_path: Optional[str]
    ) -> Dict:
        """Generate predictions using LSTM model"""
        # Load data if path provided
        if data is None and data_path:
            data = self.data_loader.load_dataset(data_path)
        
        if data is None:
            return {'error': 'No data provided'}
        
        # Prepare data
        X_train, X_test, y_train, y_test, metadata = self.data_loader.prepare_data(data, test_size=0.0)
        
        # Prepare LSTM data
        lookback = 10  # Default lookback, should match training
        X_lstm, _, y_lstm, _ = self.data_loader.prepare_lstm_data(
            X_test, X_test, y_test, y_test, lookback=lookback
        )
        
        # Generate predictions
        predictions_scaled = model.predict(X_lstm)
        
        # Inverse transform predictions
        predictions = metadata['scaler'].inverse_transform(
            predictions_scaled.reshape(-1, 1)
        ).flatten()
        
        return {
            'predictions': predictions.tolist(),
            'target_column': metadata['target_col'],
            'model_type': 'lstm',
            'dataset': f"{dataset_folder}/{dataset_file}",
            'timestamp': datetime.now().isoformat()
        }
    
    def batch_predict(
        self,
        dataset_folder: str,
        dataset_file: str,
        model_types: list = ['linear_regression', 'arima', 'lstm'],
        data: Optional[pd.DataFrame] = None,
        data_path: Optional[str] = None
    ) -> Dict:
        """
        Generate predictions using multiple models
        
        Args:
            dataset_folder: Dataset folder name
            dataset_file: Dataset file name (without extension)
            model_types: List of model types to use
            data: Input data as DataFrame (optional)
            data_path: Path to input data CSV file (optional)
            
        Returns:
            Dictionary with predictions from all models
        """
        results = {
            'dataset': f"{dataset_folder}/{dataset_file}",
            'timestamp': datetime.now().isoformat(),
            'predictions': {}
        }
        
        for model_type in model_types:
            try:
                pred_result = self.predict(
                    dataset_folder, dataset_file, model_type, data, data_path
                )
                if 'error' not in pred_result:
                    results['predictions'][model_type] = pred_result
                else:
                    results['predictions'][model_type] = {'error': pred_result['error']}
            except Exception as e:
                results['predictions'][model_type] = {'error': str(e)}
        
        return results
    
    def get_available_models(self) -> list:
        """
        Get list of available trained models
        
        Returns:
            List of available models as (dataset_folder, dataset_file, model_type) tuples
        """
        available_models = []
        
        for model_type in ['linear_regression', 'arima', 'lstm']:
            model_dir = os.path.join(self.models_dir, model_type, 'models')
            if not os.path.exists(model_dir):
                continue
            
            for filename in os.listdir(model_dir):
                if model_type == 'lstm' and filename.endswith('.h5'):
                    # Extract dataset info from filename
                    base_name = filename.replace('_lstm.h5', '')
                    parts = base_name.split('_', 1)
                    if len(parts) == 2:
                        available_models.append((parts[0], parts[1], model_type))
                elif (model_type == 'linear_regression' and filename.endswith('_lr.pkl')) or \
                     (model_type == 'arima' and filename.endswith('_arima.pkl')):
                    # Extract dataset info from filename
                    base_name = filename.replace(f'_{model_type}.pkl', '')
                    parts = base_name.split('_', 1)
                    if len(parts) == 2:
                        available_models.append((parts[0], parts[1], model_type))
        
        return available_models


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Prediction Service for Forecasting Models')
    parser.add_argument('--dataset-folder', type=str, required=True, help='Dataset folder name')
    parser.add_argument('--dataset-file', type=str, required=True, help='Dataset file name (without extension)')
    parser.add_argument('--model-type', type=str, required=True, choices=['linear_regression', 'arima', 'lstm'], help='Model type')
    parser.add_argument('--data-path', type=str, help='Path to input data CSV file')
    parser.add_argument('--n-periods', type=int, help='Number of periods to forecast (for ARIMA)')
    parser.add_argument('--output', type=str, help='Output JSON file path')
    parser.add_argument('--models-dir', type=str, default='../models', help='Directory containing trained models')
    
    args = parser.parse_args()
    
    # Initialize prediction service
    service = PredictionService(models_dir=args.models_dir)
    
    # Generate predictions
    result = service.predict(
        dataset_folder=args.dataset_folder,
        dataset_file=args.dataset_file,
        model_type=args.model_type,
        data_path=args.data_path,
        n_periods=args.n_periods
    )
    
    # Output results
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Predictions saved to {args.output}")
    else:
        print(json.dumps(result, indent=2))

