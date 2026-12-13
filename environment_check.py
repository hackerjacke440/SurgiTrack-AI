import sys

import cv2
import numpy as np
import torch
import ultralytics

print("=" * 45)
print("       SURGITRACK AI - ENVIRONMENT CHECK")
print("=" * 45)
print(f"Python:       {sys.version.split()[0]}")
print(f"OpenCV:       {cv2.__version__}")
print(f"NumPy:        {np.__version__}")
print(f"PyTorch:      {torch.__version__}")
print(f"Ultralytics:  {ultralytics.__version__}")
print("-" * 45)

if torch.cuda.is_available():
    print("GPU:          Available")
    print(f"Device:       {torch.cuda.get_device_name(0)}")
else:
    print("GPU:          Not available")
    print("Device:       CPU")

print("-" * 45)
print("Environment check completed.")
