# EmergencyVehicleDetection
🚦 AI-powered emergency vehicle detector for smart traffic systems — built with YOLOv5, PyTorch &amp; Roboflow
# 🚨 Emergency Vehicle Detection

Detects and classifies vehicles as **emergency** or **non-emergency** using a fine-tuned YOLOv5 model — built and trained on Google Colab.

---

## 📋 What This Notebook Does

The notebook `EmergencyVehicleDetection.ipynb` has the following steps:

### Step 1 — Install Roboflow
```python
!pip install roboflow
```

### Step 2 — Download Dataset
Downloads the **Emergency vs Non-Emergency Vehicle** dataset (Version 7) from Roboflow in COCO format.

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("yolov7-v0erh").project("emergency-nonemergency-vehicle")
version = project.version(7)
dataset = version.download("coco")
```

### Step 3 — Convert COCO → YOLO Format
Reads `_annotations.coco.json`, converts each bounding box from COCO format `[x_min, y_min, width, height]` to normalized YOLO format `[x_center, y_center, width, height]`, copies images to `/processed_dataset/images/` and writes `.txt` label files to `/processed_dataset/labels/`.

```python
def coco_to_yolo_bbox(image_width, image_height, bbox):
    x_min, y_min, width, height = bbox
    x_center = x_min + width / 2.0
    y_center = y_min + height / 2.0
    return [
        x_center / image_width,
        y_center / image_height,
        width / image_width,
        height / image_height,
    ]
```

Also creates `data.yaml`:
```yaml
train: /content/processed_dataset/images
val: /content/processed_dataset/images
nc: 2
names: ['emergency', 'non-emergency']
```

### Step 4 — Clone YOLOv5 & Install Dependencies
```bash
git clone https://github.com/ultralytics/yolov5.git
cd /content/yolov5
pip install -r requirements.txt
```

### Step 5 — Train the Model
Fine-tunes YOLOv5s on the emergency vehicle dataset using transfer learning from pretrained COCO weights.

```bash
python train.py \
  --img 640 \
  --batch 16 \
  --epochs 5 \
  --data /content/data.yaml \
  --weights yolov5s.pt
```

Best weights are saved to `runs/train/exp/weights/best.pt`.

### Step 6 — Download Trained Weights
```python
from google.colab import files
files.download("runs/train/exp/weights/best.pt")
```

### Step 7 — Inference on a Single Image
```python
import torch

model = torch.hub.load('ultralytics/yolov5', 'custom', path='runs/train/exp/weights/best.pt')

results = model("/content/test2.jpg")
results.show()
results.save()
```

### Step 8 — Batch Inference on All Test Images
Loops through every image in the test folder, runs detection, displays and saves results.

```python
test_dir = "/content/emergency-nonemergency-vehicle-7/test"

for img_name in os.listdir(test_dir):
    img_path = os.path.join(test_dir, img_name)
    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        results = model(img_path)
        results.show()
        results.save(save_dir="runs/test_results")
```

---

## 🛠️ Tech Stack

| | |
|---|---|
| Model | YOLOv5s (fine-tuned) |
| Framework | PyTorch |
| Dataset | Roboflow — COCO format |
| Platform | Google Colab |
| Classes | `emergency`, `non-emergency` |

---

## ▶️ How to Run

1. Open `EmergencyVehicleDetection.ipynb` in Google Colab
2. Replace `YOUR_API_KEY` with your Roboflow API key
3. Run all cells top to bottom
4. Trained weights will be saved and downloaded as `best.pt`

---

## 📁 Output Structure

```
runs/
└── train/
    └── exp/
        └── weights/
            ├── best.pt    ← best model weights
            └── last.pt    ← last epoch weights

runs/test_results/         ← saved inference images with bounding boxes
```

---

## ⚠️ Note

- Replace the hardcoded API key with your own Roboflow key before running
- `best.pt` is not included in this repo due to file size — train it yourself using the notebook
