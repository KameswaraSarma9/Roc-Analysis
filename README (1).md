# Contactless Fingerprint Auth — Unified Pipeline (All 5 Assignments)

Rather than 5 separate silo projects, this builds ONE pipeline where each
assignment is a stage that feeds the next — which is how they'd actually
compose in a real SDK:

```
finger detection -> quality gate (Asn.4) -> liveness check (Asn.3)
  -> segmentation & rectification -> FIR encoding (Asn.1)
  -> matching against enrolled DB (Asn.2, threshold from Asn.5's ROC/EER)
```

## No real data available here
No phone/camera/dataset was available in this environment (LivDet/FVC2002
need an access request; SOCOFing needs a Kaggle account + a physical
printer/screen to photograph). **`datagen.py`** generates a synthetic
stand-in dataset instead — every other script runs unchanged on real
`cv2.imread`-loaded photos. **Before you submit, regenerate everything with
your own real captures** (see "Before you submit" below).

## Files
| File | Assignment | Purpose |
|---|---|---|
| `datagen.py` | shared | synthetic fingerprint/defect/spoof generator |
| `capture_pipeline.py` | 1 (+ orchestrator) | end-to-end pipeline w/ timing, FIR encoding |
| `matching_fusion.py` | 2 | ORB baseline + Gabor texture + fusion |
| `fusion_eval.py` | 2 | baseline vs fused ROC comparison |
| `liveness_features.py` | 3 | handcrafted anti-spoof features |
| `liveness_train.py` / `liveness_infer.py` / `liveness_eval.py` | 3 | train / infer / APCER-BPCER-EER eval |
| `quality_assessment.py` / `quality_app.py` / `test_quality.py` | 4 | 5 metrics + gate + Streamlit UI |
| `collect_scores.py` / `roc_analysis.py` / `roc_utils.py` | 5 | genuine/impostor scoring + ROC/EER |
| `report.pdf` | all | written report covering every assignment's questions |
| `liveness_model.pth`, `scores.json`, `*.png` | — | trained model, saved scores, generated plots |

## Run everything
```bash
pip install opencv-python numpy scikit-learn joblib matplotlib streamlit --break-system-packages

python datagen.py              # build the synthetic dataset (or point scripts at real data)
python test_quality.py         # Assignment 4
python liveness_train.py       # Assignment 3
python liveness_eval.py
python fusion_eval.py          # Assignment 2
python collect_scores.py       # Assignment 5
python roc_analysis.py
python capture_pipeline.py     # Assignment 1 + full end-to-end run
streamlit run quality_app.py   # interactive QC UI
```

## Before you submit
1. Replace `synthetic_data/matching/person_XX/` with real captures of ~10+
   real fingers, 3+ captures each (Assignment 2 & 5).
2. Replace `synthetic_data/liveness/live` and `.../spoof` with real photos
   of a real finger vs. a printed photo / screen replay (30+ each,
   Assignment 3), then rerun `liveness_train.py` + `liveness_eval.py`.
3. Replace `synthetic_data/quality/*` with 20 real phone photos across the
   5 defect categories (Assignment 4, Part D), rerun `test_quality.py`.
4. Take the 4 required quality-app screenshots by running
   `streamlit run quality_app.py` on each defect category.
5. Re-read `report.pdf` and update any numbers that changed once you're
   using real data instead of synthetic renders.
