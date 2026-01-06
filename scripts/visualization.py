"""
Visualization Module for Time-Series Forecasting Pipeline
Helper functions for plotting predictions vs actuals
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import os
from typing import Optional
import logging

# Configure matplotlib for large datasets
plt.rcParams['agg.path.chunksize'] = 10000  # Handle large paths
plt.rcParams['path.simplify'] = True
plt.rcParams['path.simplify_threshold'] = 0.1

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def plot_predictions(
    y_actual: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Predictions vs Actuals",
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6)
):
    """
    Plot predictions vs actual values
    
    Args:
        y_actual: Actual values
        y_pred: Predicted values
        title: Plot title
        save_path: Path to save the figure (optional)
        figsize: Figure size (width, height)
    """
    plt.figure(figsize=figsize)
    plt.plot(y_actual, label='Actual', linewidth=2, alpha=0.7)
    plt.plot(y_pred, label='Predicted', linewidth=2, alpha=0.7)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Time Step', fontsize=12)
    plt.ylabel('Value', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    plt.close()


def plot_predictions_subset(
    y_actual: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Predictions vs Actuals (Subset)",
    n_points: int = 200,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6)
):
    """
    Plot predictions vs actual values (subset for clarity)
    
    Args:
        y_actual: Actual values
        y_pred: Predicted values
        title: Plot title
        n_points: Number of points to plot (from the end)
        save_path: Path to save the figure (optional)
        figsize: Figure size (width, height)
    """
    # Take last n_points for clarity
    n_points = min(n_points, len(y_actual))
    y_actual_subset = y_actual[-n_points:]
    y_pred_subset = y_pred[-n_points:]
    
    plt.figure(figsize=figsize)
    plt.plot(y_actual_subset, label='Actual', linewidth=2, alpha=0.7)
    plt.plot(y_pred_subset, label='Predicted', linewidth=2, alpha=0.7)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Time Step', fontsize=12)
    plt.ylabel('Value', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    plt.close()


def plot_residuals(
    y_actual: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Residuals Plot",
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6),
    max_points: int = 50000
):
    """
    Plot residuals (errors) between actual and predicted values
    
    Args:
        y_actual: Actual values
        y_pred: Predicted values
        title: Plot title
        save_path: Path to save the figure (optional)
        figsize: Figure size (width, height)
        max_points: Maximum number of points to plot (for large datasets)
    """
    residuals = y_actual - y_pred
    
    # Downsample if dataset is too large
    if len(residuals) > max_points:
        # Use uniform sampling to reduce points
        step = len(residuals) // max_points
        indices = np.arange(0, len(residuals), step)
        residuals_plot = residuals[indices]
        logger.info(f"Downsampled residuals from {len(residuals)} to {len(residuals_plot)} points for plotting")
    else:
        residuals_plot = residuals
    
    plt.figure(figsize=figsize)
    plt.plot(residuals_plot, linewidth=1.5, alpha=0.7, color='red')
    plt.axhline(y=0, color='black', linestyle='--', linewidth=1)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Time Step', fontsize=12)
    plt.ylabel('Residual', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    plt.close()


def plot_metrics_comparison(
    metrics_dict: dict,
    title: str = "Model Metrics Comparison",
    save_path: Optional[str] = None,
    figsize: tuple = (10, 6)
):
    """
    Plot bar chart comparing metrics across models
    
    Args:
        metrics_dict: Dictionary with model names as keys and metrics as values
        title: Plot title
        save_path: Path to save the figure (optional)
        figsize: Figure size (width, height)
    """
    models = list(metrics_dict.keys())
    metrics = ['RMSE', 'MAE', 'R²']
    
    # Prepare data
    rmse_values = [metrics_dict[model].get('RMSE', 0) for model in models]
    mae_values = [metrics_dict[model].get('MAE', 0) for model in models]
    r2_values = [metrics_dict[model].get('R²', 0) for model in models]
    
    x = np.arange(len(models))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Normalize RMSE and MAE for comparison (or use separate y-axis)
    ax2 = ax.twinx()
    
    bars1 = ax.bar(x - width, rmse_values, width, label='RMSE', alpha=0.8)
    bars2 = ax.bar(x, mae_values, width, label='MAE', alpha=0.8)
    bars3 = ax2.bar(x + width, r2_values, width, label='R²', alpha=0.8, color='green')
    
    ax.set_xlabel('Models', fontsize=12)
    ax.set_ylabel('RMSE / MAE', fontsize=12)
    ax2.set_ylabel('R²', fontsize=12, color='green')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(loc='upper left')
    ax2.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    plt.close()
