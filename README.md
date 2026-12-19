# 🦺 VisionGuard – AI-Based Helmet and Safety Vest Detection System

**AI-Based Workplace Safety Monitoring System**

---

## 1. Project Introduction

VisionGuard looks at **images** and **uploaded videos** and checks whether workers are following basic safety rules. It uses a YOLO object-detection model to find **persons, helmets and safety vests**, then decides for each person whether they are safe.

> The app has only two input options: **Image Detection** and **Video Detection**. There is no webcam / live-camera feature.

## 2. Project Objectives

- Detect persons, safety helmets and safety vests with computer vision.
- Link each helmet/vest to the correct person (not just "a helmet exists somewhere").
- Show a clear safety result for every person.
- Provide a simple web interface suitable for a college demonstration.

## 3. Features

- 📷 Image upload (JPG, JPEG, PNG) with boxes, class names and confidence scores
- 🎥 Video upload (MP4, AVI) processed frame by frame with a live preview
- Per-person safety status:

| Status | Meaning |
|---|---|
| 🟢 SAFE | Helmet + Vest detected |
| 🟠 HELMET MISSING | Vest detected, helmet missing |
| 🟠 VEST MISSING | Helmet detected, vest missing |
| 🔴 SAFETY VIOLATION | Helmet and vest both missing |

- Adjustable confidence and association thresholds
- Download of processed image / video
- Friendly error messages (missing model, invalid/empty files, nothing detected)

## 4. Technologies Used

| Tool | Purpose |
|---|---|
| Python | Programming language |
| Ultralytics YOLO | Object detection model |
| OpenCV | Reading images/videos and drawing boxes |
| Streamlit | Web user interface |
| NumPy / Pandas | Arrays and result tables |
| imageio-ffmpeg | Makes the processed video playable in the browser |

## 5. System Architecture

```
 Upload (Image / Video)
          │
          ▼
  OpenCV reads frame(s)
          │
          ▼
  YOLO model (models/best.pt)
  → person / helmet / vest boxes + confidence
          │
          ▼
  utils/safety_logic.py
  → match helmets & vests to persons (overlap rule)
  → decide SAFE / HELMET MISSING / VEST MISSING / VIOLATION
          │
          ▼
  OpenCV draws boxes + status
          │
          ▼
  Streamlit shows image / video + summary table
```

**How the person ↔ helmet/vest matching works**

1. Every person box is split into zones: **head zone** (top 35 %) and **torso zone** (15 %–75 % of the height).
2. A helmet belongs to a person if at least *association threshold* (default 40 %) of the helmet box lies inside that person's head zone. A vest is checked against the torso zone in the same way.
3. If two people compete for the same helmet/vest, the one with the larger overlap wins.

## 6. Project Folder Structure

```
VisionGuard/
├── app.py                  # Streamlit interface
├── detect.py               # YOLO loading, detection, drawing, image/video processing
├── requirements.txt        # Python packages
├── README.md               # This file
├── models/
│   └── best.pt             # YOUR trained model (you add this)
├── utils/
│   ├── __init__.py
│   └── safety_logic.py     # Safety rules + person/helmet/vest matching
└── output/                 # Processed images/videos are saved here
```

## 7. VS Code Setup

1. Install **Python 3.10, 3.11 or 3.12** from <https://www.python.org/downloads/>. On the first installer screen tick **"Add python.exe to PATH"**.
2. Install **Visual Studio Code** from <https://code.visualstudio.com/>.
3. In VS Code open *Extensions* (`Ctrl+Shift+X`) and install **Python** (by Microsoft).
4. Open the project: **File → Open Folder… → VisionGuard**.
5. Open a terminal: **Terminal → New Terminal** (use *PowerShell* or *Command Prompt*).

Check Python works:

```
python --version
```

## 8. Python Virtual Environment Setup

Inside the `VisionGuard` folder, in the VS Code terminal:

```
python -m venv venv
```

Activate it:

```
# PowerShell
venv\Scripts\Activate.ps1

# Command Prompt (cmd)
venv\Scripts\activate.bat
```

You should now see `(venv)` at the start of the terminal line.

> If PowerShell says *"running scripts is disabled"*, run once:
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`
> then activate again. (Or simply use Command Prompt.)

Tell VS Code to use it: press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose the one inside `venv`.

## 9. Package Installation

With `(venv)` active:

```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This downloads PyTorch too, so it can take several minutes (a few GB).

## 10. How to Add `best.pt`

1. Train a model with the classes `person`, `helmet`, `vest` (see sections 14 and 15).
2. Copy the trained file to:

```
VisionGuard/models/best.pt
```

The name must be exactly `best.pt`. Without it, the app shows instructions instead of running. VisionGuard never creates fake detections.

## 11. How to Run the Project

```
streamlit run app.py
```

Your browser opens at `http://localhost:8501`. To stop the app, press `Ctrl+C` in the terminal.

## 12. How to Use Image Detection

1. Choose **📷 Image Detection** in the sidebar.
2. (Optional) open **⚙️ Detection Settings** to change thresholds.
3. Upload a JPG / JPEG / PNG image.
4. The processed image appears with boxes, class names, confidence scores and safety status.
5. Read the per-person messages and table below the image, or download the result.

## 13. How to Use Video Detection

1. Choose **🎥 Video Detection** in the sidebar.
2. Upload an MP4 or AVI file.
3. Click **🚀 Start Video Detection**.
4. Watch the progress bar and live preview while frames are processed.
5. When finished, play or download the processed video and read the summary.

Tips: short videos (10–30 s) are best on a laptop without a GPU. Large videos are resized to a maximum width of 960 px for speed. The default Streamlit upload limit is 200 MB; to raise it run
`streamlit run app.py --server.maxUploadSize 500`.

## 14. Dataset Preparation

You need images with bounding-box labels for **person**, **helmet** and **vest**.

**Where to find datasets (free):**
- Roboflow Universe – search *"helmet vest detection"* or *"construction site safety"* → export in **YOLOv8** format.
- Kaggle – search *"safety helmet vest dataset"* or *"construction site safety"*.

Always check the dataset licence and class list.

**Required folder layout** (YOLO format):

```
dataset/
├── data.yaml
├── train/
│   ├── images/   (.jpg)
│   └── labels/   (.txt)
├── valid/
│   ├── images/
│   └── labels/
└── test/         (optional)
    ├── images/
    └── labels/
```

**`data.yaml`** (use your own absolute path or relative path):

```yaml
path: dataset
train: train/images
val: valid/images
test: test/images

names:
  0: person
  1: helmet
  2: vest
```

**If your dataset has other classes** (for example `Hardhat`, `NO-Hardhat`, `Safety Vest`, `NO-Safety Vest`, `Mask`), you must remap them: keep only the classes you need and renumber them to 0/1/2. Open each dataset's `data.yaml` to see which number means what, then edit `OLD_TO_NEW` below. Example script (save as `remap_labels.py` next to `dataset/`):

```python
from pathlib import Path

# old class id -> new class id   (EDIT THIS to match your dataset!)
OLD_TO_NEW = {5: 0,   # Person       -> person
              0: 1,   # Hardhat      -> helmet
              7: 2}   # Safety Vest  -> vest
# Every other class (NO-Hardhat, Mask, ...) is dropped.

for label_file in Path("dataset").rglob("labels/*.txt"):
    new_lines = []
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if parts and int(parts[0]) in OLD_TO_NEW:
            parts[0] = str(OLD_TO_NEW[int(parts[0])])
            new_lines.append(" ".join(parts))
    label_file.write_text("\n".join(new_lines))
print("Done")
```

Make a backup of the dataset first – the script overwrites the label files.

> Person boxes must cover the whole body (head to feet) for the head/torso zone logic to work well.

## 15. YOLO Model Training

Train with the same virtual environment (Ultralytics is already installed).

**Command line:**

```
yolo detect train data=dataset/data.yaml model=yolov8n.pt epochs=50 imgsz=640 batch=8 workers=0
```

- `yolov8n.pt` is the small, fast pretrained model (downloaded automatically).
- `epochs=50` is a good start; use 100 for better accuracy.
- `workers=0` avoids common Windows data-loader errors.
- With an NVIDIA GPU add `device=0`. Without a GPU it still works but is slow; consider **Google Colab** (free GPU) for training.

**Or in Python:**

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(data="dataset/data.yaml", epochs=50, imgsz=640, batch=8, workers=0)
```

**After training**, the best model is saved at:

```
runs/detect/train/weights/best.pt
```

(If you trained several times the folder may be `train2`, `train3`, …)

Copy it to `VisionGuard/models/best.pt`. Check the training results in `runs/detect/train/` (`results.png`, confusion matrix) – good models reach mAP50 above 0.7.

## 16. Common Errors and Solutions

| Problem | Solution |
|---|---|
| `'streamlit' is not recognized` | The virtual environment is not active. Run `venv\Scripts\activate.bat`, then `pip install -r requirements.txt`. |
| PowerShell: "running scripts is disabled" | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, or use Command Prompt. |
| App says *Model file not found* | Put your trained model at `models/best.pt` (exact name). |
| Warning: model missing classes | Your model's class names must be `person`, `helmet`, `vest` (see dataset remapping). |
| `ModuleNotFoundError: ultralytics` / `cv2` | Activate `venv` and run `pip install -r requirements.txt` again. |
| "No person detected" | Lower the confidence threshold, use a clearer image, or train with more person images. |
| Everybody shows SAFETY VIOLATION although they wear gear | Lower the association threshold (e.g. 0.25) and make sure the model detects helmets/vests (check confidence). |
| Processed video does not play in the browser | Re-run `pip install imageio-ffmpeg`; or download the video and open it with VLC. |
| Upload says file too large | Run `streamlit run app.py --server.maxUploadSize 500`. |
| Port already in use | `streamlit run app.py --server.port 8502` |
| Training: `DataLoader worker exited` / shared-memory error | Add `workers=0` to the training command. |
| Training: CUDA out of memory | Lower `batch` (e.g. `batch=4`) or `imgsz=480`. |
| Installation is very slow | PyTorch is large (~2 GB). Wait, or use a better connection. |

## 17. Future Scope

- Detect more PPE: gloves, goggles, safety shoes, face masks
- Alert system (sound, e-mail, SMS) when a violation is found
- Save a violation report (CSV/PDF) with time stamps and snapshots
- Track each worker across video frames with object tracking (ID per person)
- Dashboard with charts and violation history stored in a database
- Deployment on cloud or edge devices (Jetson, Raspberry Pi) – *a possible later extension; not part of this project*
- Larger/more diverse datasets for better accuracy in poor light, rain, and crowded scenes

---

Made for educational use. The accuracy depends entirely on the quality of your trained `best.pt` model.
