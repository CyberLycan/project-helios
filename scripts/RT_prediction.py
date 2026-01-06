from prometheus_exporter import PrometheusExporter
from prediction_service import PredictionService

# Initialize exporter
exporter = PrometheusExporter(port=8000, models_dir="../models")
exporter.start()

# Initialize prediction service
service = PredictionService(models_dir="../models")

# Generate predictions
predictions = service.predict(
    dataset_folder="ec2_metrics",
    dataset_file="system_performance_metrics",
    model_type="linear_regression",
    data_path="../datasets/ec2_metrics/system_performance_metrics.csv"
)

# Update Prometheus metrics
if 'predictions' in predictions:
    for i, pred_value in enumerate(predictions['predictions'][:10]):  # Update first 10
        exporter.update_prediction_metrics(
            dataset="ec2_metrics/system_performance_metrics",
            model="linear_regression",
            target=predictions.get('target_column', 'unknown'),
            predicted_value=pred_value,
            rmse=predictions.get('metrics', {}).get('RMSE'),
            mae=predictions.get('metrics', {}).get('MAE'),
            r2=predictions.get('metrics', {}).get('R²')
        )