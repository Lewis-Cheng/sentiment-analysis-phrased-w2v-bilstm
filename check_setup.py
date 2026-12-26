"""
Pre-flight Check Script
Run this before training to verify your setup is correct
"""

import sys
import os

def check_python_version():
    """Check Python version"""
    print("Checking Python version...", end=" ")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 7:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"✗ Python {version.major}.{version.minor}.{version.micro} (Need 3.7+)")
        return False

def check_packages():
    """Check required packages"""
    print("\nChecking required packages:")
    packages = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'sklearn': 'scikit-learn',
        'gensim': 'Gensim',
        'tqdm': 'tqdm'
    }
    
    all_ok = True
    for pkg, name in packages.items():
        try:
            __import__(pkg)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - Run: pip install {pkg}")
            all_ok = False
    
    return all_ok

def check_optional_packages():
    """Check optional packages"""
    print("\nChecking optional packages:")
    
    try:
        import optuna
        print(f"  ✓ Optuna (for hyperparameter tuning)")
    except ImportError:
        print(f"  ⚠ Optuna not installed (optional for --mode tune)")
        print(f"    Install with: pip install optuna")

def check_data_files():
    """Check data files exist"""
    print("\nChecking data files:")
    files = ['train.csv', 'train_unlabel.csv', 'test.csv']
    
    all_ok = True
    for filename in files:
        if os.path.exists(filename):
            size = os.path.getsize(filename) / (1024 * 1024)  # MB
            print(f"  ✓ {filename} ({size:.1f} MB)")
        else:
            print(f"  ✗ {filename} - NOT FOUND")
            all_ok = False
    
    return all_ok

def check_gpu():
    """Check GPU availability"""
    print("\nChecking GPU availability:")
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            print(f"  ✓ GPU detected: {device_name}")
            print(f"    CUDA version: {torch.version.cuda}")
            return True
        else:
            print(f"  ⚠ No GPU detected - Training will use CPU (slower)")
            print(f"    This is OK but will take longer")
            return True
    except Exception as e:
        print(f"  ✗ Error checking GPU: {e}")
        return False

def estimate_training_time():
    """Estimate training time"""
    print("\nEstimated training time:")
    try:
        import torch
        if torch.cuda.is_available():
            print("  Basic training:      ~30-45 minutes")
            print("  With pseudo-label:   ~1.5-2 hours")
            print("  Hyperparameter tune: ~3-4 hours")
        else:
            print("  Basic training:      ~2-3 hours (CPU)")
            print("  With pseudo-label:   ~5-6 hours (CPU)")
            print("  Hyperparameter tune: ~15-20 hours (CPU)")
    except:
        pass

def check_disk_space():
    """Check available disk space"""
    print("\nChecking disk space:")
    try:
        import shutil
        total, used, free = shutil.disk_usage(".")
        free_gb = free / (1024**3)
        
        if free_gb > 5:
            print(f"  ✓ {free_gb:.1f} GB available (need ~2-3 GB)")
        else:
            print(f"  ⚠ {free_gb:.1f} GB available (may need more space)")
    except:
        print(f"  ? Could not check disk space")

def check_script_exists():
    """Check if main script exists"""
    print("\nChecking project files:")
    files = {
        'improved_sentiment_classifier.py': 'Main training script',
        'README_IMPROVED.md': 'Documentation',
        'requirements.txt': 'Dependencies list'
    }
    
    all_ok = True
    for filename, desc in files.items():
        if os.path.exists(filename):
            print(f"  ✓ {filename}")
        else:
            print(f"  ✗ {filename} - {desc} missing")
            all_ok = False
    
    return all_ok

def main():
    print("="*70)
    print("Pre-flight Check for Improved LSTM Sentiment Classifier")
    print("="*70)
    print()
    
    checks = []
    
    # Run all checks
    checks.append(("Python version", check_python_version()))
    checks.append(("Required packages", check_packages()))
    check_optional_packages()
    checks.append(("Data files", check_data_files()))
    checks.append(("GPU", check_gpu()))
    check_disk_space()
    checks.append(("Project files", check_script_exists()))
    estimate_training_time()
    
    # Summary
    print("\n" + "="*70)
    print("Summary:")
    print("="*70)
    
    all_passed = all(result for _, result in checks)
    
    for check_name, result in checks:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:8} {check_name}")
    
    print("="*70)
    
    if all_passed:
        print("\n✓ All checks passed! You're ready to train.")
        print("\nQuick start:")
        print("  python improved_sentiment_classifier.py --epochs 5")
        print("\nFull training:")
        print("  python improved_sentiment_classifier.py --use_pseudo_labeling")
        print()
    else:
        print("\n✗ Some checks failed. Please fix the issues above before training.")
        print("\nTo install missing packages:")
        print("  pip install -r requirements.txt")
        print()
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())
