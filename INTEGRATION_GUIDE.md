# EcoPulse AI — Backend Integration Guide (Phase 10)

This guide explains how the main **EcoPulse Backend** connects to the standalone **EcoPulse Duplicate Waste Incident Detector** service without modifying existing Waste Photo Classification or complaint features.

## 1. Integration Flow

1. Citizen submits a photo via **WhatsApp** or **EcoPulse Website**.
2. Existing EcoPulse Backend runs the existing **Waste Photo Classifier**.
3. If classified as waste, the backend calls `POST /detect-duplicate` on this service with the photo, `report_id`, `citizen_id`, GPS (`latitude`, `longitude`), `reported_at`, and a unique `idempotency_key` (for example, the WhatsApp message ID).
4. Based on `decision`:
   - `NEW_INCIDENT` → Create a new municipal incident & work assignment.
   - `DUPLICATE_INCIDENT` → Link citizen's report to `matched_incident_id` via `POST /incidents/{incident_id}/link-report` (no duplicate work assignment; citizen report preserved).
   - `POSSIBLE_DUPLICATE` / `MANUAL_REVIEW` → Save citizen report and route to the municipal officer review queue (especially when `recommended_action == "REVIEW_FOR_REOPEN_OR_NEW_INCIDENT"`).

## 2. Running the Service Locally (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
uvicorn api:app --host 0.0.0.0 --port 8001 --reload
```

Interactive Swagger docs: `http://localhost:8001/docs`

## 3. API Request & Response Examples

### Health Check
```bash
curl http://localhost:8001/health
```

### Detect Duplicate
```bash
curl -X POST http://localhost:8001/detect-duplicate \
  -F "image=@photo_b.jpg" \
  -F "report_id=REP_2026_002" \
  -F "citizen_id=CIT_991" \
  -F "latitude=19.5681" \
  -F "longitude=74.2113" \
  -F "reported_at=2026-12-26T10:08:00+05:30" \
  -F "idempotency_key=wamid.HBgMOTE5..."
```

Example JSON response:
```json
{
  "report_id": "REP_2026_002",
  "decision": "DUPLICATE_INCIDENT",
  "matched_incident_id": "EP101",
  "visual_similarity": 0.9124,
  "siamese_similarity": null,
  "siamese_status": "MODEL_NOT_TRAINED",
  "hash_match": "NONE",
  "gps_distance_meters": 45.88,
  "gps_status": "NEARBY",
  "time_difference_minutes": 8.0,
  "time_status": "IMMEDIATE",
  "incident_status": "IN_PROGRESS",
  "reason": "Strong visual evidence aligned with nearby GPS (45.88 m) and active incident EP101.",
  "recommended_action": "LINK_REPORT_TO_EXISTING_INCIDENT",
  "idempotent_replay": false
}
```

### Link Report to Existing Incident
```bash
curl -X POST http://localhost:8001/incidents/EP101/link-report \
  -H "Content-Type: application/json" \
  -d '{"report_id":"REP_2026_002","citizen_id":"CIT_991","reason":"Confirmed same pile"}'
```

## 4. Model Training & Deployment (Google Colab → Local/Server)

1. Collect real incident-grouped waste photos under `dataset/images/incident_001/`, `incident_002/`, etc. (2–4 angles per pile).
2. Generate leakage-free splits: `python -m training.generate_pairs`
3. Upload the repo & dataset to **Google Colab (T4 GPU)** and run:
   ```bash
   python -m training.train --epochs 15 --batch-size 16
   python -m training.evaluate --checkpoint models/siamese_best.pt --max-fpr 0.05
   ```
4. Copy `models/siamese_best.pt` into `models/` and update thresholds in `DecisionThresholds` based on the real validation FPR/F1 report. Restart `uvicorn`—`/health` will automatically switch from `MODEL_NOT_TRAINED` to the trained `model_version`.

## 5. Production Database & Failure-Handling Strategy

- **PostgreSQL + PostGIS:** Local dev/tests use SQLite (`DATABASE_URL=sqlite:///./ecopulse_duplicate.db`). For production, install `psycopg2-binary` and `geoalchemy2`, point `DATABASE_URL` to PostgreSQL/PostGIS, and pre-filter candidate incidents with `ST_DWithin(geom, ST_MakePoint(:lon, :lat)::geography, :radius_meters)`. Do not claim PostgreSQL production readiness until tested against a live PostgreSQL instance.
- **Timeouts & Retries:** Call `/detect-duplicate` with a 5–8 second timeout and always pass `idempotency_key` (WhatsApp message ID) so retries never create duplicate records.
- **Fail-Safe Fallback:** If this service is temporarily unreachable or returns HTTP 5xx, the main EcoPulse backend should **still accept the citizen's complaint** and tag it `DUPLICATE_CHECK_PENDING` for asynchronous review rather than dropping the report.
