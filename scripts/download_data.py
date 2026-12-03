#!/usr/bin/env python
"""Download the Edge-IIoTset ML-EdgeIIoT-dataset.csv (157,800 flows) from a public Hugging Face mirror.

The paper used the 2.2M-row DNN-EdgeIIoT-dataset.csv from Kaggle (needs a Kaggle account:
`kaggle datasets download -d mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot
-f "Edge-IIoTset dataset/Selected dataset for ML and DL/DNN-EdgeIIoT-dataset.csv"`).
If you have that file, pass it to run_experiment.py with --csv.
"""
import os, sys, urllib.request
URL = ("https://huggingface.co/datasets/Sunayanajagadesh/ML_EdgeIIoT_dataset/resolve/main/"
       "ML-EdgeIIoT-dataset.csv")
dest = sys.argv[1] if len(sys.argv) > 1 else "data/ML-EdgeIIoT-dataset.csv"
os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
if not os.path.exists(dest):
    urllib.request.urlretrieve(URL, dest)
print(dest, os.path.getsize(dest), "bytes")
