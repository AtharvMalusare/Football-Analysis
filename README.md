# ⚽ Tactical AI: Multimodal Computer Vision Pipeline for Real-Time Soccer Analysis

> **Author:** Atharv Malusare
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://python.org)
[![YOLO](https://img.shields.io/badge/YOLO-v11-orange)](https://ultralytics.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)](https://opencv.org)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-purple)](https://trychroma.com)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%2FLLaVA-red)](https://ollama.com)

---

## 📌 Project Overview

A comprehensive Computer Vision and AI pipeline designed to extract **professional-grade tactical insights** from standard 2D soccer broadcast footage. By combining custom-trained YOLO11 object detection, ByteTrack occlusion handling, and Homography transformations, the system maps distorted camera pixels into real-world 2D coordinates (in meters).

The pipeline also integrates a **Multimodal Retrieval-Augmented Generation (RAG) system**, allowing users to query tactical events — such as transitions, high-presses, and team shape — using natural language, powered by local Vision-Language Models (VLMs) and ChromaDB.

---

## 🏗️ Core Architecture & Pipeline

### 1. Detection & Tracking

- **YOLO11 Object Detection** — Custom-trained model to identify Players, Goalkeepers, Referees, and the Ball.
- **Supervision + ByteTrack** — Robust multi-object tracking that maintains stable player IDs even during heavy occlusions or camera panning.

### 2. Feature Extraction & Analytics

- **Team Assignment (K-Means Clustering)** — Extracts player bounding boxes and clusters pixel colors to automatically differentiate between Team 1, Team 2, and Referees.
- **Ball Possession Engine** — Calculates proximity thresholds between player feet and ball coordinates to assign possession and calculate overall team ball-control percentages.

### 3. Spatial Transformation & Metrics

- **Perspective Transformation (Homography)** — Uses `cv2.findHomography` to map broadcast camera pixels to a flat, 2D top-down pitch representation.
- **Speed & Distance Estimation** — Calculates player movement in real-world meters and km/h across 5-second rolling windows, effectively filtering out pixel-jitter.

### 4. Multimodal RAG Database (Tactical Assistant)

- **Data Chunking** — Tracking data is exported to JSON, converting spatial coordinates into semantic movement summaries for rolling 5-second windows.
- **Vector Database** — Stores textual tactical summaries in **ChromaDB**.
- **Visual-Language Inference** — Queries retrieve the most relevant tactical window, extract the specific annotated video frame, and pass both the pre-calculated movement data and the image to **LLaVA (via Ollama)** for deep tactical Q&A.

<img width="856" height="972" alt="image" src="https://github.com/user-attachments/assets/9fc592ec-1230-4ccf-b341-3154c2529497" />

---

## 📊 Model Performance & Metrics

The object detection module was trained on a **highly imbalanced custom dataset** (12,228 player instances vs. 519 ball instances). Despite the class imbalance, the model achieves robust overall performance:

| Metric | Value | Confidence Threshold |
|--------|-------|----------------------|
| **Precision** | 1.00 | @ 0.886 |
| **F1-Score** | 0.83 | @ 0.241 |

### Class-Specific Accuracy (Normalized Confusion Matrix)

| Class | Accuracy | Notes |
|-------|----------|-------|
| **Players** | 0.98 | Excellent — stable foundation for ByteTrack |
| **Referees** | 0.93 | Strong differentiation from players |
| **Goalkeepers** | 0.81 | Successfully distinct from field players |
| **Ball** | 0.43 | Hardest class due to motion blur, occlusion & dataset imbalance |

> ⚠️ The ball is most frequently confused with the background (0.57 false-negative rate). Future iterations will address this using **temporal interpolation** and **dedicated small-object detection heads**.

---

## 📂 Repository Structure

```
CV-Project-Sports/
├── main.py                         # Master execution script for the CV pipeline
├── export_to_json.py               # Bridge script: Converts .pkl tracks to RAG JSON
├── build_database.py               # Chunks data and builds ChromaDB vector store
├── query_system.py                 # CLI interface for Multimodal VLM querying
├── models/
│   └── best.pt                     # Custom YOLO11 weights
├── tracker/                        # YOLO inference, ByteTrack, and annotation drawing
├── view_transformer/               # OpenCV Homography and coordinate mapping
├── team_assigner/                  # K-Means color clustering logic
├── player_ball_assigner/           # Possession proximity mathematics
├── speed_and_distance_estimator/   # Temporal velocity calculations
├── utils/                          # Video read/write and bounding box math
└── tactical_db/                    # Persistent ChromaDB storage (auto-generated)
```

---

## 🚀 Installation & Setup

### 1. Clone the repository and set up the environment

```bash
git clone https://github.com/amalusar/CV-Project-Sports.git
cd CV-Project-Sports
python -m venv venv
source venv/bin/activate        # On Windows: .\venv\Scripts\activate
```

### 2. Install dependencies

> ⚡ A CUDA-capable GPU is strongly recommended for optimal tracking and LLM inference.

```bash
pip install ultralytics supervision scikit-learn opencv-python pandas chromadb ollama
```

### 3. Set up the local LLM (Ollama)

Ensure [Ollama](https://ollama.com) is installed on your system, then pull the LLaVA model:

```bash
ollama run llava
```

---

## 🏃‍♂️ Usage Guide

The pipeline runs in three sequential phases:

### Phase 1 — Generate Tactical Video & Tracking Data

Place your target video in `input_videos/` and run the main pipeline. This outputs an annotated `.avi` file and saves tracking data to `stubs/track_stubs.pkl`.

```bash
python main.py
```

### Phase 2 — Build the Tactical Brain

Convert tracking data into spatial JSON, then build the semantic vector database.

```bash
python export_to_json.py
python build_database.py
```

### Phase 3 — Query the System

Launch the Multimodal AI assistant to ask natural language questions about match tactics.

```bash
python query_system.py
```

**Example query:**

```
"Look at the spatial data. Is Team 1 playing a high defensive line, and who is moving the fastest on the counter-attack?"
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Object Detection | YOLO11 (Ultralytics) |
| Multi-Object Tracking | ByteTrack (via Supervision) |
| Team Classification | K-Means Clustering (scikit-learn) |
| Spatial Mapping | OpenCV Homography (`cv2.findHomography`) |
| Vector Database | ChromaDB |
| Vision-Language Model | LLaVA (via Ollama) |
| Data Processing | Python, Pandas, NumPy |

---

## 🔮 Future Work

- [ ] Temporal interpolation for improved ball tracking
- [ ] Dedicated small-object detection heads for the ball class
- [ ] Support for multi-camera input and fusion
- [ ] Web-based UI for tactical query interface
- [ ] Integration with live broadcast streams

---

## 📄 License

This project is for academic and research purposes. See [LICENSE](LICENSE) for details.
