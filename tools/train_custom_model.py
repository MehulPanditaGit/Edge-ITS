import os
import logging
from pathlib import Path

# 1. Force the local project 'datasets' directory
local_datasets_dir = Path("datasets").resolve()
local_datasets_dir.mkdir(parents=True, exist_ok=True)

# 2. Import ultralytics modules
import ultralytics.utils
import ultralytics.data.utils
import ultralytics.engine.trainer
from ultralytics import YOLO

# 3. Patch DATASETS_DIR
ultralytics.utils.DATASETS_DIR = local_datasets_dir
ultralytics.data.utils.DATASETS_DIR = local_datasets_dir
ultralytics.utils.SETTINGS['datasets_dir'] = str(local_datasets_dir)

# 4. Patch read_results_csv to use standard python 'csv' module instead of polars
def custom_read_results_csv(self):
    import csv
    results_path = self.save_dir / "results.csv"
    if not results_path.exists():
        return {}
    try:
        with open(results_path, 'r') as f:
            reader = list(csv.DictReader(f))
            if reader:
                return {k.strip(): float(v) for k, v in reader[-1].items() if v.strip()}
    except Exception as e:
        logging.warning(f"Failed to parse results.csv with standard reader: {e}")
    return {}

# Apply the patch directly to Ultralytics BaseTrainer
ultralytics.engine.trainer.BaseTrainer.read_results_csv = custom_read_results_csv

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    logging.info("Edge-ITS Phase 7: Lightweight Transfer Learning")
    logging.info(f"Patched Ultralytics DATASETS_DIR location to: {local_datasets_dir}")
    logging.info("Patched Ultralytics CSV reader to bypass polars ARM compatibility issues.")

    logging.info("Initializing baseline model: yolov8n.pt")
    model = YOLO("yolov8n.pt")
    
    dataset_yaml = "coco8.yaml"
    epochs = 3           # Short for demonstration
    batch_size = 2       # Memory safety on CPU
    img_size = 640
    device = "cpu"       # Snapdragon CPU
    
    output_dir = os.path.abspath("models/checkpoints")
    experiment_name = "edge_its_finetuned"
    
    logging.info(f"Starting fine-tuning on {dataset_yaml} for {epochs} epochs on {device}...")
    
    # Execute Training
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        project=output_dir,
        name=experiment_name,
        exist_ok=True,
        save=True,
        plots=False,      # Disables plot generation to keep it clean and fast
        verbose=True
    )
    
    logging.info("Training complete!")
    
    # Validate
    metrics = model.val()
    
    logging.info("=== Evaluation Metrics ===")
    logging.info(f"mAP50-95: {metrics.box.map:.4f}")
    logging.info(f"mAP50   : {metrics.box.map50:.4f}")
    
    best_model_path = os.path.join(output_dir, experiment_name, "weights", "best.pt")
    logging.info(f"New custom model saved successfully to: {best_model_path}")
    logging.info(f"You can now run Phase 3 with: --model {best_model_path}")

if __name__ == "__main__":
    main()