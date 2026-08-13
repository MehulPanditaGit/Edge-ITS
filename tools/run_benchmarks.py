import os
import json
import csv
import logging
from typing import List

from edge_its.benchmarking.benchmarker import RuntimeBenchmarker
from edge_its.runtimes.pytorch_runtime import PyTorchRuntime
from edge_its.runtimes.onnx_runtime import ONNXRuntimeCPU
from edge_its.runtimes.qnn_runtime import QNNRuntime

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def save_benchmark_outputs(results: List[dict], output_dir: str = "results/benchmarks"):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Save JSON
    json_path = os.path.join(output_dir, "benchmark_results.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=4)
    logging.info(f"Saved JSON benchmark report to: {json_path}")
    
    # 2. Save CSV
    csv_path = os.path.join(output_dir, "benchmark_results.csv")
    if results:
        keys = results[0].keys()
        with open(csv_path, 'w', newline='') as f:
            dict_writer = csv.DictWriter(f, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(results)
    logging.info(f"Saved CSV benchmark report to: {csv_path}")

def print_markdown_table(results: List[dict]):
    print("\n" + "="*85)
    print("           EDGE-ITS RUNTIME BENCHMARK COMPARISON (Snapdragon X Elite)")
    print("="*85)
    
    headers = ["Runtime Adapter", "Backend / Device", "Model Size", "Infer Avg", "Infer P95", "E2E FPS", "Peak RAM"]
    
    print(f"| {headers[0]:<18} | {headers[1]:<25} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<10} | {headers[5]:<8} | {headers[6]:<8} |")
    print("|" + "-"*20 + "|" + "-"*27 + "|" + "-"*12 + "|" + "-"*12 + "|" + "-"*12 + "|" + "-"*10 + "|" + "-"*10 + "|")
    
    for r in results:
        r_name = r["runtime_name"]
        backend = f"{r['backend']} ({r['device']})"[:25]
        size = f"{r['model_size_mb']} MB"
        i_avg = f"{r['infer_avg_ms']} ms"
        i_p95 = f"{r['infer_p95_ms']} ms"
        fps = f"{r['fps']} FPS"
        ram = f"{r['peak_memory_mb']} MB"
        
        print(f"| {r_name:<18} | {backend:<25} | {size:<10} | {i_avg:<10} | {i_p95:<10} | {fps:<8} | {ram:<8} |")
        
    print("="*85 + "\n")

def main():
    video_path = "sample.mp4"
    if not os.path.exists(video_path):
        logging.error(f"Sample video not found at {video_path}. Please download it first.")
        return

    # Ensure ONNX model exists
    onnx_path = "models/exported/yolov8n.onnx"
    if not os.path.exists(onnx_path):
        from tools.export_onnx import main as export_onnx
        export_onnx()

    benchmarker = RuntimeBenchmarker(video_source=video_path, num_frames=150, warmup_frames=10)
    
    runtimes_to_test = [
        (PyTorchRuntime(conf_threshold=0.35), "yolov8n.pt"),
        (ONNXRuntimeCPU(conf_threshold=0.35), "models/exported/yolov8n.onnx"),
        (QNNRuntime(conf_threshold=0.35), "models/exported/yolov8n.onnx")
    ]

    all_results = []
    for runtime_inst, model_path in runtimes_to_test:
        res = benchmarker.benchmark_runtime(runtime_inst, model_path)
        all_results.append(res)

    save_benchmark_outputs(all_results)
    print_markdown_table(all_results)

if __name__ == "__main__":
    main()