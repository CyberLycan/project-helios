"""
Prometheus Exporter for Helios ML Forecasting
---------------------------------------------
Exports all forecasting metrics (RMSE, MAE, R², predicted/actual values, latency, etc.)
for Prometheus scraping.

This version fixes:
 - Handling of list / NumPy values from prediction loops
 - Ensures counters increment properly
 - Robustly parses summary_results.json in any structure
 - Thread-safe updates for concurrent ML services
"""

import os
import json
import time
import logging
import threading
import numpy as np
from typing import Optional, Any
from http.server import HTTPServer, BaseHTTPRequestHandler
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("prometheus_exporter")

# ------------------------------------------------------------
# Prometheus Metrics Registry
# ------------------------------------------------------------
prediction_metrics = {
    "rmse": Gauge("forecast_rmse", "Root Mean Squared Error", ["dataset", "model", "target"]),
    "mae": Gauge("forecast_mae", "Mean Absolute Error", ["dataset", "model", "target"]),
    "r2": Gauge("forecast_r2", "R-squared Score", ["dataset", "model", "target"]),
    "predicted_value": Gauge("forecast_predicted_value", "Predicted Value", ["dataset", "model", "target"]),
    "actual_value": Gauge("forecast_actual_value", "Actual Value", ["dataset", "model", "target"]),
    "prediction_count": Counter("forecast_predictions_total", "Total number of predictions", ["dataset", "model", "target"]),
    "training_status": Gauge("forecast_training_status", "Model training status (1=trained, 0=not trained)", ["dataset", "model", "target"]),
}

prediction_latency = Histogram(
    "forecast_prediction_latency_seconds",
    "Time spent making predictions",
    ["dataset", "model", "target"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)


# ------------------------------------------------------------
# HTTP Handler
# ------------------------------------------------------------
class MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/metrics":
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPE_LATEST)
            self.end_headers()
            self.wfile.write(generate_latest())
        elif self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"healthy"}')
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass  # silence default HTTP logs


# ------------------------------------------------------------
# Exporter Class
# ------------------------------------------------------------
class PrometheusExporter:
    """Exporter class that exposes ML forecasting metrics."""

    def __init__(self, port: int = 8000, models_dir: str = "../models"):
        self.port = port
        self.models_dir = models_dir
        self.server: Optional[HTTPServer] = None
        self.thread: Optional[threading.Thread] = None
        self.is_running = False
        self.lock = threading.Lock()

        # Attach metrics
        self.forecast_rmse = prediction_metrics["rmse"]
        self.forecast_mae = prediction_metrics["mae"]
        self.forecast_r2 = prediction_metrics["r2"]
        self.forecast_predicted_value = prediction_metrics["predicted_value"]
        self.forecast_actual_value = prediction_metrics["actual_value"]
        self.forecast_predictions_total = prediction_metrics["prediction_count"]
        self.forecast_training_status = prediction_metrics["training_status"]
        self.forecast_prediction_latency_seconds = prediction_latency

    # --------------------- Server Control ---------------------
    def start(self):
        try:
            self.server = HTTPServer(("0.0.0.0", self.port), MetricsHandler)
            self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self.thread.start()
            self.is_running = True
            logger.info(f"Prometheus exporter started on port {self.port}")
            logger.info(f"→ Metrics: http://localhost:{self.port}/metrics")
            logger.info(f"→ Health : http://localhost:{self.port}/health")
        except Exception as e:
            logger.error(f"Failed to start exporter: {e}")
            raise

    def stop(self):
        if self.server:
            self.server.shutdown()
            self.is_running = False
            logger.info("Prometheus exporter stopped")

    # --------------------- Metric Helpers ---------------------
    def _coerce_scalar(self, value: Any) -> Optional[float]:
        """Convert lists/arrays/scalars to a float safely."""
        if value is None:
            return None
        try:
            if isinstance(value, (list, tuple, np.ndarray)):
                if len(value) == 0:
                    return None
                value = value[-1]
            return float(value)
        except Exception:
            return None

    def observe_latency(self, dataset: str, model: str, target: str, latency: float):
        try:
            self.forecast_prediction_latency_seconds.labels(dataset=dataset, model=model, target=target).observe(latency)
        except Exception as e:
            logger.warning(f"Latency observe failed for {dataset}/{model}: {e}")

    def update_prediction_metrics(
        self,
        dataset: str,
        model: str,
        target: str,
        predicted_value: Optional[Any] = None,
        actual_value: Optional[Any] = None,
        rmse: Optional[float] = None,
        mae: Optional[float] = None,
        r2: Optional[float] = None,
        latency: Optional[float] = None,
    ):
        """Update all forecast metrics safely and thread-safe."""
        with self.lock:
            try:
                pval = self._coerce_scalar(predicted_value)
                aval = self._coerce_scalar(actual_value)

                if pval is not None:
                    self.forecast_predicted_value.labels(dataset=dataset, model=model, target=target).set(pval)
                    self.forecast_predictions_total.labels(dataset=dataset, model=model, target=target).inc()

                if aval is not None:
                    self.forecast_actual_value.labels(dataset=dataset, model=model, target=target).set(aval)

                if rmse is not None:
                    self.forecast_rmse.labels(dataset=dataset, model=model, target=target).set(float(rmse))
                if mae is not None:
                    self.forecast_mae.labels(dataset=dataset, model=model, target=target).set(float(mae))
                if r2 is not None:
                    self.forecast_r2.labels(dataset=dataset, model=model, target=target).set(float(r2))

                if latency is not None:
                    self.observe_latency(dataset, model, target, float(latency))
            except Exception as e:
                logger.error(f"Error updating metrics for {dataset}/{model}: {e}", exc_info=True)

    # --------------------- Summary JSON Parsing ---------------------
    def _iter_results_entries(self, results: Any):
        if isinstance(results, list):
            yield from results
        elif isinstance(results, dict):
            yield from results.values()

    def _safe_get_metric(self, metrics_obj: dict, keys):
        for k in keys:
            if k in metrics_obj:
                try:
                    return float(metrics_obj[k])
                except Exception:
                    pass
        return None

    def update_metrics_from_results(self, results_file: str = "summary_results.json"):
        """Parse model summaries from file and update RMSE/MAE/R2 metrics."""
        results_path = os.path.join(self.models_dir, results_file)
        if not os.path.exists(results_path):
            logger.warning(f"Results file not found: {results_path}")
            return

        try:
            with open(results_path, "r", encoding="utf-8") as f:
                results = json.load(f)

            updated = 0
            for dataset_result in self._iter_results_entries(results):
                dataset_folder = dataset_result.get("dataset_folder", dataset_result.get("dataset", "unknown"))
                dataset_file = dataset_result.get("dataset_file", dataset_result.get("file", "unknown"))
                dataset_name = f"{dataset_folder}/{dataset_file}"
                target_col = dataset_result.get("target_column", "unknown")
                models = dataset_result.get("models", {}) or {}

                if not models:
                    for k, v in dataset_result.items():
                        if k not in ("dataset_folder", "dataset_file", "target_column") and isinstance(v, dict):
                            models = v
                            break

                for model_name, model_result in models.items():
                    if not isinstance(model_result, dict):
                        continue
                    status = str(model_result.get("status", "unknown")).lower()
                    if status not in ("success", "ok", "trained", "true", "1"):
                        self.forecast_training_status.labels(dataset=dataset_name, model=model_name, target=target_col).set(0)
                        continue

                    metrics = model_result.get("metrics", model_result)
                    rmse = self._safe_get_metric(metrics, ["RMSE", "rmse", "rmse_value", "Rmse"])
                    mae = self._safe_get_metric(metrics, ["MAE", "mae", "mae_value", "Mae"])
                    r2 = self._safe_get_metric(metrics, ["R²", "R2", "r2", "R_squared", "R-squared"])

                    if rmse is not None:
                        self.forecast_rmse.labels(dataset=dataset_name, model=model_name, target=target_col).set(rmse)
                    if mae is not None:
                        self.forecast_mae.labels(dataset=dataset_name, model=model_name, target=target_col).set(mae)
                    if r2 is not None:
                        self.forecast_r2.labels(dataset=dataset_name, model=model_name, target=target_col).set(r2)

                    self.forecast_training_status.labels(dataset=dataset_name, model=model_name, target=target_col).set(1)
                    updated += 1

            logger.info(f"Updated {updated} model-summary metrics from {results_path}")
        except Exception as e:
            logger.error(f"Error parsing {results_path}: {e}", exc_info=True)

    def set_training_status(self, dataset: str, model: str, target: str, status: int):
        with self.lock:
            try:
                self.forecast_training_status.labels(dataset=dataset, model=model, target=target).set(int(status))
            except Exception:
                pass


# ------------------------------------------------------------
# Runner
# ------------------------------------------------------------
def run_exporter(port: int = 8000, models_dir: str = "../models", update_interval: int = 60):
    exporter = PrometheusExporter(port=port, models_dir=models_dir)
    exporter.start()
    exporter.update_metrics_from_results()

    try:
        while True:
            time.sleep(update_interval)
            exporter.update_metrics_from_results()
    except KeyboardInterrupt:
        exporter.stop()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prometheus Exporter for Helios ML Forecasting")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--models-dir", type=str, default="../models")
    parser.add_argument("--update-interval", type=int, default=60)
    args = parser.parse_args()

    run_exporter(port=args.port, models_dir=args.models_dir, update_interval=args.update_interval)
