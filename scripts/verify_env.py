"""
Run this after installing requirements.txt to confirm your laptop is ready.
Usage:  python scripts/verify_env.py
"""
import importlib
import sys


def check(module_name, friendly_name=None):
    friendly_name = friendly_name or module_name
    try:
        mod = importlib.import_module(module_name)
        version = getattr(mod, "__version__", "unknown version")
        print(f"[OK]   {friendly_name:<15} {version}")
        return True
    except ImportError as e:
        print(f"[FAIL] {friendly_name:<15} not installed ({e})")
        return False


def main():
    print(f"Python: {sys.version}\n")

    ok = True
    ok &= check("torch")
    ok &= check("torchvision")
    ok &= check("anomalib")
    ok &= check("faiss", "faiss-cpu")
    ok &= check("cv2", "opencv-python")
    ok &= check("albumentations")
    ok &= check("sklearn", "scikit-learn")

    print()
    try:
        import torch
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("Running on CPU. PatchCore's feature extraction + nearest-neighbour")
            print("search will work, just slower per image than on a GPU. Fine for")
            print("Phase 1 prototyping on a small subset.")
    except ImportError:
        pass

    print()
    if ok:
        print("Environment looks good. Proceed to Step 3 in README.md.")
    else:
        print("Some packages are missing. Run: pip install -r requirements.txt")


if __name__ == "__main__":
    main()