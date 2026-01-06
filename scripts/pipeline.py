"""
Main Pipeline for Time-Series Forecasting
Orchestrates training of all models across all datasets
"""

import os
import json
import numpy as np
from datetime import datetime
from typing import Dict, List
import logging

from data_loader import DataLoader
from models.linear_regression_model import LinearRegressionForecaster
from models.arima_model import ARIMAForecaster
from models.lstm_model import LSTMForecaster
from visualization import plot_predictions, plot_predictions_subset, plot_residuals

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ForecastingPipeline:
    """Main pipeline for training and evaluating forecasting models"""
    
    def __init__(
        self,
        datasets_dir: str = "../datasets",
        models_dir: str = "../models",
        test_size: float = 0.2,
        lstm_lookback: int = 10
    ):
        """
        Initialize Forecasting Pipeline
        
        Args:
            datasets_dir: Path to datasets directory
            models_dir: Path to save models and outputs
            test_size: Proportion of data for testing
            lstm_lookback: Number of timesteps to look back for LSTM
        """
        self.datasets_dir = datasets_dir
        self.models_dir = models_dir
        self.test_size = test_size
        self.lstm_lookback = lstm_lookback
        
        # Initialize data loader
        self.data_loader = DataLoader(datasets_dir=datasets_dir)
        
        # Create models directory structure
        os.makedirs(models_dir, exist_ok=True)
        for model_type in ['linear_regression', 'arima', 'lstm']:
            os.makedirs(os.path.join(models_dir, model_type, 'visuals'), exist_ok=True)
            os.makedirs(os.path.join(models_dir, model_type, 'models'), exist_ok=True)
    
    def process_dataset(
        self,
        dataset_folder: str,
        dataset_path: str
    ) -> Dict:
        """
        Process a single dataset through all models
        
        Args:
            dataset_folder: Name of dataset folder
            dataset_path: Path to dataset CSV file
            
        Returns:
            Dictionary with results and metrics
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing dataset: {dataset_folder}/{os.path.basename(dataset_path)}")
        logger.info(f"{'='*60}")
        
        results = {
            'dataset_folder': dataset_folder,
            'dataset_file': os.path.basename(dataset_path),
            'models': {}
        }
        
        try:
            # Load dataset
            df = self.data_loader.load_dataset(dataset_path)
            if df is None:
                logger.warning(f"Failed to load dataset: {dataset_path}")
                return results
            
            # Prepare data
            X_train, X_test, y_train, y_test, metadata = self.data_loader.prepare_data(
                df, test_size=self.test_size
            )
            
            logger.info(f"Dataset shape: {df.shape}")
            logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
            logger.info(f"Target column: {metadata['target_col']}")
            
            # Train and evaluate each model
            results['models'] = {
                'linear_regression': self._train_linear_regression(
                    X_train, X_test, y_train, y_test, metadata, dataset_folder, dataset_path
                ),
                'arima': self._train_arima(
                    y_train, y_test, metadata, dataset_folder, dataset_path
                ),
                'lstm': self._train_lstm(
                    X_train, X_test, y_train, y_test, metadata, dataset_folder, dataset_path
                )
            }
            
            logger.info(f"Successfully processed dataset: {dataset_folder}")
            
        except Exception as e:
            logger.error(f"Error processing dataset {dataset_path}: {str(e)}", exc_info=True)
            results['error'] = str(e)
        
        return results
    
    def _train_linear_regression(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        metadata: Dict,
        dataset_folder: str,
        dataset_path: str
    ) -> Dict:
        """Train and evaluate Linear Regression model"""
        logger.info("\n--- Training Linear Regression Model ---")
        
        try:
            # Initialize and train model
            model = LinearRegressionForecaster()
            model.train(X_train, y_train)
            
            # Make predictions
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # Evaluate
            metrics = model.evaluate(X_test, y_test)
            
            # Inverse transform predictions and actuals for visualization
            y_test_original = metadata['original_y_test']
            y_pred_test_original = metadata['scaler'].inverse_transform(
                y_pred_test.reshape(-1, 1)
            ).flatten()
            
            # Save model
            model_filename = f"{dataset_folder}_{os.path.splitext(os.path.basename(dataset_path))[0]}_lr.pkl"
            model_path = os.path.join(self.models_dir, 'linear_regression', 'models', model_filename)
            model.save(model_path)
            
            # Save visualizations
            viz_filename = f"{dataset_folder}_{os.path.splitext(os.path.basename(dataset_path))[0]}_lr"
            viz_path = os.path.join(self.models_dir, 'linear_regression', 'visuals', f"{viz_filename}_predictions.png")
            plot_predictions_subset(
                y_test_original, y_pred_test_original,
                title=f"Linear Regression - {dataset_folder}/{os.path.basename(dataset_path)}",
                save_path=viz_path
            )
            
            viz_residuals_path = os.path.join(self.models_dir, 'linear_regression', 'visuals', f"{viz_filename}_residuals.png")
            plot_residuals(
                y_test_original, y_pred_test_original,
                title=f"Linear Regression Residuals - {dataset_folder}/{os.path.basename(dataset_path)}",
                save_path=viz_residuals_path
            )
            
            return {
                'metrics': metrics,
                'model_path': model_path,
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error training Linear Regression: {str(e)}", exc_info=True)
            return {'status': 'error', 'error': str(e)}
    
    def _train_arima(
        self,
        y_train: np.ndarray,
        y_test: np.ndarray,
        metadata: Dict,
        dataset_folder: str,
        dataset_path: str
    ) -> Dict:
        """Train and evaluate ARIMA model"""
        logger.info("\n--- Training ARIMA Model ---")
        
        try:
            # ARIMA doesn't scale well to very large datasets - downsample if needed
            max_arima_samples = 100000  # Maximum samples for ARIMA training
            original_train_size = len(y_train)
            
            if len(y_train) > max_arima_samples:
                # Downsample using uniform sampling
                step = len(y_train) // max_arima_samples
                indices = np.arange(0, len(y_train), step)
                y_train_sampled = y_train[indices]
                logger.info(f"Downsampling ARIMA training data from {original_train_size} to {len(y_train_sampled)} samples")
            else:
                y_train_sampled = y_train
            
            # Initialize and train model
            model = ARIMAForecaster(auto_order=True)
            model.train(y_train_sampled)
            
            # Make predictions for test period
            n_periods = len(y_test)
            y_pred_test = model.predict(n_periods=n_periods)
            
            # Align predictions
            if len(y_pred_test) != len(y_test):
                # Use fitted values if available
                fitted_values = model.fitted_model.fittedvalues.values
                if len(fitted_values) >= len(y_test):
                    y_pred_test = fitted_values[-len(y_test):]
                else:
                    # Fallback: use last value repeated
                    last_value = fitted_values[-1] if len(fitted_values) > 0 else np.mean(y_train)
                    y_pred_test = np.full(len(y_test), last_value)
            
            # Evaluate
            metrics = model.evaluate(y_test)
            
            # Inverse transform for visualization
            y_test_original = metadata['original_y_test']
            y_pred_test_original = metadata['scaler'].inverse_transform(
                y_pred_test.reshape(-1, 1)
            ).flatten()
            
            # Save model
            model_filename = f"{dataset_folder}_{os.path.splitext(os.path.basename(dataset_path))[0]}_arima.pkl"
            model_path = os.path.join(self.models_dir, 'arima', 'models', model_filename)
            model.save(model_path)
            
            # Save visualizations
            viz_filename = f"{dataset_folder}_{os.path.splitext(os.path.basename(dataset_path))[0]}_arima"
            viz_path = os.path.join(self.models_dir, 'arima', 'visuals', f"{viz_filename}_predictions.png")
            plot_predictions_subset(
                y_test_original, y_pred_test_original,
                title=f"ARIMA - {dataset_folder}/{os.path.basename(dataset_path)}",
                save_path=viz_path
            )
            
            viz_residuals_path = os.path.join(self.models_dir, 'arima', 'visuals', f"{viz_filename}_residuals.png")
            plot_residuals(
                y_test_original, y_pred_test_original,
                title=f"ARIMA Residuals - {dataset_folder}/{os.path.basename(dataset_path)}",
                save_path=viz_residuals_path
            )
            
            return {
                'metrics': metrics,
                'model_path': model_path,
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error training ARIMA: {str(e)}", exc_info=True)
            return {'status': 'error', 'error': str(e)}
    
    def _train_lstm(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        metadata: Dict,
        dataset_folder: str,
        dataset_path: str
    ) -> Dict:
        """Train and evaluate LSTM model"""
        logger.info("\n--- Training LSTM Model ---")
        
        try:
            # Prepare LSTM data (3D format)
            X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm = self.data_loader.prepare_lstm_data(
                X_train, X_test, y_train, y_test, lookback=self.lstm_lookback
            )
            
            logger.info(f"LSTM data shapes - Train: {X_train_lstm.shape}, Test: {X_test_lstm.shape}")
            
            # For very large datasets, downsample LSTM training data to avoid memory issues
            max_lstm_samples = 500000  # Maximum samples for LSTM training
            original_lstm_train_size = X_train_lstm.shape[0]
            
            if X_train_lstm.shape[0] > max_lstm_samples:
                # Downsample using uniform sampling
                step = X_train_lstm.shape[0] // max_lstm_samples
                indices = np.arange(0, X_train_lstm.shape[0], step)
                X_train_lstm = X_train_lstm[indices]
                y_train_lstm = y_train_lstm[indices]
                logger.info(f"Downsampling LSTM training data from {original_lstm_train_size} to {X_train_lstm.shape[0]} samples")
            
            # Initialize and train model
            model = LSTMForecaster(units=50, epochs=50, batch_size=32)
            model.train(X_train_lstm, y_train_lstm, verbose=0)
            
            # Make predictions
            y_pred_test = model.predict(X_test_lstm)
            
            # Evaluate
            metrics = model.evaluate(X_test_lstm, y_test_lstm)
            
            # Inverse transform for visualization
            y_test_original = metadata['original_y_test']
            # Align with original test size (LSTM predictions are shorter due to lookback)
            if len(y_pred_test) < len(y_test_original):
                # Pad with first prediction or use last value
                padding = np.full(len(y_test_original) - len(y_pred_test), y_pred_test[0])
                y_pred_test = np.concatenate([padding, y_pred_test])
            elif len(y_pred_test) > len(y_test_original):
                y_pred_test = y_pred_test[-len(y_test_original):]
            
            y_pred_test_original = metadata['scaler'].inverse_transform(
                y_pred_test.reshape(-1, 1)
            ).flatten()
            
            # Save model
            model_filename = f"{dataset_folder}_{os.path.splitext(os.path.basename(dataset_path))[0]}_lstm.h5"
            model_path = os.path.join(self.models_dir, 'lstm', 'models', model_filename)
            model.save(model_path)
            
            # Save visualizations
            viz_filename = f"{dataset_folder}_{os.path.splitext(os.path.basename(dataset_path))[0]}_lstm"
            viz_path = os.path.join(self.models_dir, 'lstm', 'visuals', f"{viz_filename}_predictions.png")
            plot_predictions_subset(
                y_test_original, y_pred_test_original,
                title=f"LSTM - {dataset_folder}/{os.path.basename(dataset_path)}",
                save_path=viz_path
            )
            
            viz_residuals_path = os.path.join(self.models_dir, 'lstm', 'visuals', f"{viz_filename}_residuals.png")
            plot_residuals(
                y_test_original, y_pred_test_original,
                title=f"LSTM Residuals - {dataset_folder}/{os.path.basename(dataset_path)}",
                save_path=viz_residuals_path
            )
            
            return {
                'metrics': metrics,
                'model_path': model_path,
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error training LSTM: {str(e)}", exc_info=True)
            return {'status': 'error', 'error': str(e)}
    
    def run(self):
        """Run the complete pipeline across all datasets"""
        logger.info("="*60)
        logger.info("Starting Forecasting Pipeline")
        logger.info("="*60)
        
        # Get all datasets
        datasets = self.data_loader.get_all_datasets()
        
        if not datasets:
            logger.warning("No datasets found!")
            return
        
        logger.info(f"Found {len(datasets)} dataset(s) to process")
        
        # Process each dataset
        all_results = []
        for dataset_folder, dataset_path in datasets:
            try:
                results = self.process_dataset(dataset_folder, dataset_path)
                all_results.append(results)
            except Exception as e:
                logger.error(f"Failed to process {dataset_path}: {str(e)}", exc_info=True)
                continue
        
        # Save summary results
        summary_path = os.path.join(self.models_dir, 'summary_results.json')
        with open(summary_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        
        logger.info(f"\n{'='*60}")
        logger.info("Pipeline completed!")
        logger.info(f"Results saved to: {summary_path}")
        logger.info(f"{'='*60}\n")
        
        # Print summary
        self._print_summary(all_results)
    
    def _print_summary(self, results: List[Dict]):
        """Print summary of results"""
        logger.info("\n" + "="*60)
        logger.info("SUMMARY OF RESULTS")
        logger.info("="*60)
        
        for result in results:
            if 'error' in result:
                logger.info(f"\n{result['dataset_folder']}/{result['dataset_file']}: ERROR - {result['error']}")
                continue
            
            logger.info(f"\n{result['dataset_folder']}/{result['dataset_file']}:")
            
            for model_name, model_result in result['models'].items():
                if model_result.get('status') == 'success':
                    metrics = model_result.get('metrics', {})
                    logger.info(f"  {model_name.upper()}:")
                    logger.info(f"    RMSE: {metrics.get('RMSE', 'N/A'):.4f}")
                    logger.info(f"    MAE: {metrics.get('MAE', 'N/A'):.4f}")
                    logger.info(f"    R²: {metrics.get('R²', 'N/A'):.4f}")
                else:
                    logger.info(f"  {model_name.upper()}: ERROR - {model_result.get('error', 'Unknown error')}")


if __name__ == "__main__":
    # Initialize and run pipeline
    pipeline = ForecastingPipeline(
        datasets_dir="../datasets",
        models_dir="../models",
        test_size=0.2,
        lstm_lookback=10
    )
    
    pipeline.run()
