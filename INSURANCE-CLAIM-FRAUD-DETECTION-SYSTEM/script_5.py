# Install required packages
import subprocess
import sys

def install_package(package):
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package, "-q"])
        print(f"✅ Installed {package}")
    except:
        print(f"❌ Failed to install {package}")

# Install required packages
packages = ['xgboost', 'imbalanced-learn', 'shap', 'lime']
for package in packages:
    install_package(package)