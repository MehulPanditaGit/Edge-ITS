import platform
import sys
import importlib

def run_diagnostics():
    print("=" * 45)
    print("   Edge-ITS Environment Diagnostic Tool")
    print("=" * 45)
    
    # OS & Architecture Check
    print(f"OS           : {platform.system()} {platform.release()}")
    print(f"Architecture : {platform.machine()}")
    print(f"Python Ver   : {sys.version.split()[0]}")
    print(f"Python Exec  : {sys.executable}")
    
    if "ARM64" not in platform.machine().upper():
        print("\n[!] WARNING: Architecture does not appear to be ARM64.")
    else:
        print("\n[+] Architecture validated as ARM64.")

    print("\n--- Core Package Verification ---")
    
    packages = [
        ("OpenCV", "cv2"),
        ("PyTorch", "torch"),
        ("TorchVision", "torchvision"),
        ("TensorFlow", "tensorflow"),
        ("Ultralytics", "ultralytics"),
        ("ONNX", "onnx"),
        ("ONNX Runtime", "onnxruntime"),
        ("PyYAML", "yaml")
    ]

    all_passed = True
    for name, module_name in packages:
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, '__version__', 'Unknown')
            print(f"[OK]   {name:<15} : {version}")
        except ImportError as e:
            print(f"[FAIL] {name:<15} : Missing! ({e})")
            all_passed = False

    print("\n" + "=" * 45)
    if all_passed:
        print("RESULT: ALL BASELINE PACKAGES INSTALLED SUCCESSFULLY.")
    else:
        print("RESULT: ENVIRONMENT INCOMPLETE. PLEASE CHECK ERRORS.")
    print("=" * 45)

if __name__ == "__main__":
    run_diagnostics()