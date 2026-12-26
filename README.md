# EcoPulse AI — Duplicate Waste Incident Detector

Independent AI module for **EcoPulse AI** that determines whether two waste photographs (potentially taken from different angles, distances, or lighting) represent the same physical garbage incident.

## Architecture

1. **Exact & Near-Duplicate Pre-Check** (`detector/image_hash.py`): SHA-256 and perceptual hash (pHash).
2. **Image Embeddings** (`detector/embedding_extractor.py`): Pre-trained visual encoder + cosine similarity.
3. **Custom Siamese Network** (`training/siamese_network.py`, `detector/siamese_predictor.py`): Shared-weight cross-angle incident matcher.
4. **GPS Matching** (`detector/gps_matcher.py`): Coordinate validation and Haversine distance scoring.
5. **Time Matching** (`detector/time_matcher.py`): Timezone-aware configurable time-window scoring.
6. **Incident Matching & Decision Engine** (`detector/incident_matcher.py`, `detector/decision_engine.py`): Lifecycle-aware decisioning (`NEW_INCIDENT`, `DUPLICATE_INCIDENT`, `POSSIBLE_DUPLICATE`, `MANUAL_REVIEW`).

## Local Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

> **Note:** Install PyTorch (CPU or CUDA build) only after completing the Phase 1 GPU/VRAM hardware audit.
