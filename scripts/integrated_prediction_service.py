"""
Integrated Prediction Service (Final Stable Version)
----------------------------------------------------
Streams live predictions to an existing Prometheus Exporter.
Fixes missing actual value and histogram count updates.
"""

import os
import time
import logging
import numpy as np
from typing import Optional
from prometheus_exporter import PrometheusExporter
from prediction_service import PredictionService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("integrated_prediction_service")


class IntegratedPredictionService:
    """Integrated service that generates predictions and exports metrics to Prometheus."""

    def __init__(
        self,
        models_dir: str = "../models",
        exporter_port: int = 8010,
        update_interval: int = 60,
        external_exporter: Optional[PrometheusExporter] = None
    ):
        self.models_dir = models_dir
        self.exporter_port = exporter_port
        self.update_interval = update_interval

        # Initialize model prediction handler
        self.prediction_service = PredictionService(models_dir=models_dir)

        # Attach to existing exporter if available
        if external_exporter is not None:
            self.exporter = external_exporter
            logger.info(f"Using existing Prometheus exporter on port {exporter_port}")
        else:
            # Fallback: create a local exporter if none running
            self.exporter = PrometheusExporter(port=exporter_port, models_dir=models_dir)
            self.exporter.start()
            logger.warning(f"No external exporter detected — started local one on port {exporter_port}")

        logger.info(f"Integrated Prediction Service initialized on port {exporter_port}")

    def run_continuous_predictions(
        self,
        dataset_folder: str,
        dataset_file: str,
        model_type: str,
        data_path: Optional[str] = None,
        target_column: Optional[str] = None
    ):
        """Run continuous predictions and update Prometheus metrics."""
        dataset_key = f"{dataset_folder}/{dataset_file}"
        logger.info(f"Starting continuous predictions for {dataset_key}")

        try:
            while True:
                start_time = time.time()

                predictions = self.prediction_service.predict(
                    dataset_folder=dataset_folder,
                    dataset_file=dataset_file,
                    model_type=model_type,
                    data_path=data_path
                )

                if "error" in predictions:
                    logger.error(f"Prediction error: {predictions['error']}")
                    time.sleep(self.update_interval)
                    continue

                if "predictions" in predictions:
                    target_col = target_column or predictions.get("target_column", "unknown")
                    y_pred = predictions.get("predictions", [])
                    y_true = predictions.get("actuals", [np.nan] * len(y_pred))

                    for pred_val, actual_val in zip(y_pred, y_true):
                        latency = time.time() - start_time

                        # Update prediction metrics properly
                        self.exporter.forecast_predicted_value.labels(
                            dataset=f"{dataset_key}.csv",
                            model=model_type,
                            target=target_col
                        ).set(float(pred_val))

                        self.exporter.forecast_actual_value.labels(
                            dataset=f"{dataset_key}.csv",
                            model=model_type,
                            target=target_col
                        ).set(float(actual_val) if not np.isnan(actual_val) else 0.0)

                        self.exporter.forecast_predictions_total.labels(
                            dataset=f"{dataset_key}.csv",
                            model=model_type,
                            target=target_col
                        ).inc()

                        # ✅ Properly record latency histogram count
                        self.exporter.forecast_prediction_latency_seconds.labels(
                            dataset=f"{dataset_key}.csv",
                            model=model_type,
                            target=target_col
                        ).observe(latency)

                    logger.info(
                        f"Updated {len(y_pred)} predictions for {dataset_key} "
                        f"(target={target_col}, latency={latency:.3f}s)"
                    )

                time.sleep(self.update_interval)

        except KeyboardInterrupt:
            logger.info("Stopping continuous predictions...")
            self.stop()
        except Exception as e:
            logger.error(f"Error in continuous predictions: {str(e)}", exc_info=True)
            self.stop()

    def stop(self):
        """Stop the integrated service."""
        try:
            self.exporter.stop()
        except Exception:
            pass
        logger.info("Integrated service stopped.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Integrated Prediction Service for Helios")
    parser.add_argument("--dataset-folder", type=str, required=True)
    parser.add_argument("--dataset-file", type=str, required=True)
    parser.add_argument("--model-type", type=str, default="linear_regression",
                        choices=["linear_regression", "arima", "lstm"])
    parser.add_argument("--data-path", type=str)
    parser.add_argument("--target-column", type=str)
    parser.add_argument("--models-dir", type=str, default="../models")
    parser.add_argument("--exporter-port", type=int, default=8010)
    parser.add_argument("--update-interval", type=int, default=60)
    args = parser.parse_args()

    service = IntegratedPredictionService(
        models_dir=args.models_dir,
        exporter_port=args.exporter_port,
        update_interval=args.update_interval
    )

    try:
        service.run_continuous_predictions(
            dataset_folder=args.dataset_folder,
            dataset_file=args.dataset_file,
            model_type=args.model_type,
            data_path=args.data_path,
            target_column=args.target_column
        )
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        service.stop()
