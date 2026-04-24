# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Scope

Self-contained edge deployment of the SALTE fatigue detection system, targeting **Raspberry Pi 5 + IMX500 (as a plain camera)** and the **TEV8 Agentic V1** model under constraint **C37 (15 features, no head pose)**. Not a development workspace — there is no package layout, no `__init__.py`, no tests, no `requirements.txt`. Files are copied directly onto the Pi and run via `run_host.py` or orchestrated with Docker.

Comments and log messages are in Brazilian Portuguese. Match that style.

See `..\CLAUDE.md` for the broader SALTE project context. The per-stage modules here were adapted from `DeteccaoFadigaAgentic/SALTE_INFERENCE/` by stripping pose features — `FIX:` comments mark the edits.

## Directory Contents

| File | Role |
|------|------|
| `run_host.py` | Orchestrator — argparse CLI, camera loop, logging, optional OpenCV HUD |
| `danger_video_recorder.py` | FSM de gravação ao detectar DANGER (`voted==1`): pré-roll em RAM, pós-roll, cooldown, pasta `DETECCAO_DANGER` |
| `feature_extractor_rt.py` | Per-frame: `ONNXFaceMeshBackend` (BlazeFace + FaceMesh) → `RealTimeFeatureExtractor` → `RTFrameFeatures` |
| `subject_calibrator_rt.py` | Warm-up 120s, C6-V2 best-segment baseline, per-subject Z-Norm → `CalibratedFrame` |
| `window_factory_rt.py` | 15s sliding window, aggregates to 15 TEV8 features (`FEATURE_NAMES_15`) |
| `salte_edge_runtime.py` | Alt monolithic runtime + shared `EdgeOptimizedInference`, `BlinkRuleEngine`, `InferenceGuardrails` |
| `best_model.onnx` + `.data` | TEV8 MLP weights (15 inputs → 2-class softmax) |
| `inference_config.json` | Source of truth: threshold=0.53, feature names, scaler params, training stats |
| `blazeface_detector.onnx` | Face bbox detector (128x128) |
| `face_mesh_landmark.onnx` | 468-landmark mesh (256x256) |
| `Dockerfile` + `docker-compose.yml` | ARM64 Debian bookworm image for Pi 5 (picamera2 via apt, onnxruntime/opencv via pip) |

## Run

### Direct (host Python)
```bash
python run_host.py                          # headless, picamera2 default
python run_host.py --display                # OpenCV window with HUD (q=quit, c=force calibrate)
python run_host.py --no-picamera            # dev: cv2.VideoCapture(0) webcam
python run_host.py --warmup-sec 60          # shorter warm-up for quick tests
python run_host.py --threshold 0.45         # override MLP threshold (default from config)
python run_host.py --no-danger-record       # desliga gravação FSM de incidentes
python run_host.py --danger-output-dir /mnt/usb/incidentes   # pasta absoluta para clipes
```

### Docker (Pi 5)
```bash
docker compose up -d && docker compose logs -f
```
The compose file bind-mounts `/dev` + `/run/udev:ro` and opens `device_cgroup_rules: 'c *:* rmw'` so libcamera can enumerate IMX500 devices without `privileged: true`. Falling back to `privileged: true` is the documented escape hatch. `--display` requires also mounting `/tmp/.X11-unix` and exporting `DISPLAY` (commented example in the compose file).

Runtime deps: `numpy`, `onnxruntime`, `opencv-contrib-python`. On Pi add `picamera2` (the Docker image installs it via apt, not pip — PEP 668). No PyTorch.

## Two Parallel Implementations — Read This Before Editing

This directory ships **two independent pipelines** that share only `EdgeOptimizedInference`, `BlinkRuleEngine`, and `InferenceGuardrails` from `salte_edge_runtime.py`:

**A. Per-stage streaming pipeline (used by `run_host.py`).** Dataclass-based, feeds one frame at a time through:
```
frame_bgr
  → RealTimeFeatureExtractor.process_frame()   → RTFrameFeatures  (ear_l/r/avg, ear_velocity, mar, face_detected)
  → RTSubjectCalibrator.push()                 → CalibratedFrame  (adds *_raw and *_znorm)  or None during warmup
  → OnlineWindowFactory.push()                 → dict[str, float] or None until window ready
  → EdgeOptimizedInference.predict(vec15)      → (label, prob_danger)
  → BlinkRuleEngine.evaluate(vec15)            → {'level', 'alerts', 'label'}
  → final_label = max(rules, mlp)
  → InferenceGuardrails.temporal_vote()
```
`run_host.py:build_feature_vector` materializes the 15-float vector from the aggregator dict in `FEATURE_NAMES_15` order.

**B. Monolithic `SALTEEdgePipeline` in `salte_edge_runtime.py`.** Different data contract: callers must supply a pre-computed **14-float frame vector** matching `FRAME_COL` (including blink IDs, perclos_p80, is_microsleep — things the streaming pipeline computes inside the window aggregator). Uses `CircularFrameBuffer` + `RealtimeWindowAggregator` + `SubjectCalibratorEdge`. **`run_host.py` does not use this pipeline class** — it only imports the three stateless components from the file.

When editing, be clear which pipeline you are touching. Changing `RealTimeFeatureExtractor` does not affect the monolithic pipeline; changing `RealtimeWindowAggregator` does not affect `run_host.py`.

## Invariants — Load-Bearing

Breaking these produces silent wrong predictions.

- **C37: 15 features, no pose.** `FEATURE_NAMES_15` (window_factory_rt.py), `FEATURE_NAMES` + `N_FEATURES=15` + `FRAME_COL` (14 cols) + `SubjectCalibratorEdge.ZNORM_INDICES=[0,1,2]` (salte_edge_runtime.py) all encode this. `FIX:` comments mark sites that were edited down from TEV7's 19-feature / 6-pose-index version — do not restore.
- **Selective scaling (8 of 15 indices).** `inference_config.json:scaler_indices` = `[0,1,2,3,4,5,11,12]` (ear_mean, ear_std, ear_min, ear_vel_mean, ear_vel_std, mar_mean, blink_closing_vel_mean, blink_opening_vel_mean). The other 7 (blink counts, rates, perclos, long_blink_pct, blink_regularity) are passed through raw — the model was trained on mixed units.
- **Dual representation inside the window.** `OnlineWindowFactory` aggregates **Z-normed** signals for EAR stats and MAR, but **raw** signals for EAR velocity, PERCLOS, blinks, and microsleeps (C13). `CalibratedFrame` carries both.
- **C32 Z-score clamp.** EAR/MAR Z-normed inputs are clipped to `±zscore_clamp=3.0` inside the aggregator before taking stats.
- **Fusion is max-only.** `final_label = max(rules_result['label'], mlp_label)` — the rule engine can escalate but never downgrade the MLP. `BlinkRuleEngine.evaluate` is likewise monotonic (only adds alerts).
- **Config is authoritative.** Never hardcode threshold, feature stats, or scaler values — always read from `inference_config.json`. Current threshold is **0.53**. `run_host.py` warns if `config.feature_names` diverges from `FEATURE_NAMES_15`.
- **Calibration is one-shot.** `RTSubjectCalibrator` / `SubjectCalibratorEdge` warm up for `search_sec=120s`, pick the highest-mean-EAR segment of `baseline_sec=30s` (C6-V2), then freeze. Frames before calibration pass through unchanged and the window factory emits nothing. `force_calibrate()` allows an early cut if ≥50% of baseline frames are buffered.
- **PERCLOS baseline is pushed externally.** `run_host.py` calls `window.set_perclos_baseline(baseline.ear_mean)` the first time calibration completes (FIX 2). `perclos_factor=0.65` compensates for domain shift vs. the offline FFV5 (which uses 0.80).
- **`microsleep_count` / `microsleep_total_ms` stay computed but unused by the model.** The aggregator emits them for HUD/logging; they are not in `FEATURE_NAMES_15` and must not be added to the 15-float vector.

## Window / Frame Contracts

- **Window:** 450 frames = 15s @ 30fps, stride 60 = 2s between inferences. `min_valid_ratio=0.80` of frames need `face_detected AND NOT invalid_segment`, else the window is dropped and `run_host.py` just keeps reading.
- **`FRAME_COL` (monolithic pipeline input):** 14 floats in fixed order — `ear_avg, ear_velocity, mar, face_detected, invalid_segment, blink_id, blink_duration_ms, blink_closing_vel, blink_opening_vel, is_long_blink, perclos_p80, is_microsleep, microsleep_id, frame_idx`. Missing values are `NaN`.
- **Streaming pipeline input:** just a BGR `np.ndarray` frame. Everything is computed internally.

## Typical Edits

- **Retrain / re-export model:** replace `best_model.onnx` + `.onnx.data` + `inference_config.json` as a set. `feature_names`, `scaler_indices`, and `scaler_mean/scale` must match what `OnlineWindowFactory` emits.
- **Tune rule thresholds:** `BlinkRuleEngine.__init__` defaults in `salte_edge_runtime.py` (`min_blink_rate=10`, `max_long_blink_pct=0.40`, `max_blink_dur_ms=400`, `max_regularity=1.5`).
- **Change window / stride:** pass `--window-sec` / `--stride-frames` to `run_host.py`; for the monolithic pipeline edit `SALTEEdgePipeline(window_sec=..., stride_infer=...)`. Keep `window_frames = window_sec * fps` aligned with training.
- **Adjust calibration:** `CalibrationConfig` (streaming) or `SubjectCalibratorEdge` constructor args (monolithic). `ear_min_std=0.015` / `mar_min_std=0.01` floors prevent Z-norm blow-ups when the subject sits still during warm-up.

## Face Mesh Backend

`ONNXFaceMeshBackend` replaces mediapipe. Two-stage: BlazeFace ONNX (128x128) → bbox with 25% margin → FaceMesh ONNX (256x256) → 468 landmarks in normalized `[0,1]` frame coords. `min_face_score=0.5` default. Eye landmark indices (362/385/387/263/373/380 and 33/160/158/133/153/144) match the FFV5 mesh convention used in training. `DummyBackend` returns no face — use for integration tests only.
