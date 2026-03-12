# Install TensorFlow
import subprocess
import sys

try:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "tensorflow", "-q"])
    print("✅ TensorFlow installed successfully")
except Exception as e:
    print(f"❌ Failed to install TensorFlow: {e}")
    print("Will proceed with sklearn-based autoencoder alternative")