"""
Host script — SALTE TEV8 / C37 em Raspberry Pi 5 + IMX500.

Pipeline:
  picamera2 (IMX500 como câmera comum)
    → ONNXFaceMeshBackend (BlazeFace + FaceMesh, CPU)
    → RealTimeFeatureExtractor        (per-frame: EAR, MAR, face_detected)
    → RTSubjectCalibrator             (warm-up 120s, z-norm per-subject)
    → OnlineWindowFactory             (15s window → 15 features TEV8)
    → EdgeOptimizedInference          (ONNX MLP, selective scaling, threshold 0.53)
    → BlinkRuleEngine + InferenceGuardrails
    → print / log

Uso:
  python run_host.py                          # default, headless
  python run_host.py --display                # janela com overlay
  python run_host.py --fps 30 --width 640 --height 480
  python run_host.py --warmup-sec 60          # reduz warm-up para testes

Teclas (modo --display):
  q  sair
  c  força calibração com frames coletados até agora

Assume que estão no mesmo diretório:
  best_model.onnx (+ .data), inference_config.json   ← TEV8 MLP
  blazeface_detector.onnx, face_mesh_landmark.onnx   ← face mesh
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# --- Imports do pipeline ---------------------------------------------------
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from feature_extractor_rt import (  # noqa: E402
    ONNXFaceMeshBackend,
    RealTimeFeatureExtractor,
    RTExtractorConfig,
)
from subject_calibrator_rt import (  # noqa: E402
    CalibrationConfig,
    RTSubjectCalibrator,
)
from window_factory_rt import (  # noqa: E402
    FEATURE_NAMES_15,
    OnlineWindowFactory,
    RTWindowConfig,
)
from salte_edge_runtime import (  # noqa: E402
    BlinkRuleEngine,
    EdgeOptimizedInference,
    InferenceGuardrails,
)
from danger_video_recorder import DangerVideoRecorder  # noqa: E402

logger = logging.getLogger("SALTE.host")


# --- Câmera ---------------------------------------------------------------


class CameraBackend:
    """Wrapper picamera2 (IMX500) ou cv2.VideoCapture (fallback dev)."""

    def __init__(self, width: int, height: int, fps: int, use_picamera: bool) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self._picam: Optional[object] = None
        self._cv2_cap: Optional[cv2.VideoCapture] = None

        if use_picamera:
            try:
                from picamera2 import Picamera2  # type: ignore
            except ImportError as e:
                raise RuntimeError(
                    "picamera2 não disponível. Rode com --no-picamera para usar "
                    "webcam USB, ou instale picamera2 no Pi."
                ) from e

            picam = Picamera2()
            # IMX500 como câmera comum (NN on-sensor não é usada).
            # RGB888 entra como BGR no buffer numpy — tratamos em read().
            config = picam.create_video_configuration(
                main={"size": (width, height), "format": "RGB888"},
                controls={"FrameRate": float(fps)},
            )
            picam.configure(config)
            picam.start()
            # Warm-up do sensor
            time.sleep(1.0)
            self._picam = picam
            logger.info(f"Picamera2 iniciada: {width}x{height}@{fps}")
        else:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            if not cap.isOpened():
                raise RuntimeError("Falha ao abrir cv2.VideoCapture(0)")
            self._cv2_cap = cap
            logger.info(f"cv2.VideoCapture iniciada: {width}x{height}@{fps}")

    def read(self) -> Optional[np.ndarray]:
        """Retorna frame BGR numpy [H,W,3] ou None em falha."""
        if self._picam is not None:
            # picamera2 com format=RGB888 retorna array H,W,3 — os bytes
            # vêm em ordem RGB, precisamos inverter para BGR (OpenCV)
            arr = self._picam.capture_array()  # type: ignore[attr-defined]
            if arr is None:
                return None
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

        if self._cv2_cap is not None:
            ok, frame = self._cv2_cap.read()
            return frame if ok else None

        return None

    def close(self) -> None:
        if self._picam is not None:
            try:
                self._picam.stop()  # type: ignore[attr-defined]
            except Exception:
                pass
        if self._cv2_cap is not None:
            self._cv2_cap.release()


# --- Pipeline -------------------------------------------------------------


def build_feature_vector(feats: dict) -> np.ndarray:
    """Monta o vetor de 15 floats na ordem do FEATURE_NAMES_15."""
    vec = np.zeros(len(FEATURE_NAMES_15), dtype=np.float32)
    for i, name in enumerate(FEATURE_NAMES_15):
        vec[i] = float(feats.get(name, 0.0))
    return vec


def main() -> int:
    parser = argparse.ArgumentParser(description="SALTE TEV8 host (Pi 5 + IMX500)")
    parser.add_argument("--model-dir", default=str(HERE),
                        help="Diretório com best_model.onnx + inference_config.json")
    parser.add_argument("--detector", default=str(HERE / "blazeface_detector.onnx"))
    parser.add_argument("--mesh", default=str(HERE / "face_mesh_landmark.onnx"))
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--warmup-sec", type=float, default=120.0,
                        help="Duração do warm-up para calibração (padrão 120s)")
    parser.add_argument("--baseline-sec", type=float, default=30.0,
                        help="Tamanho do segmento de baseline (C6-V2)")
    parser.add_argument("--window-sec", type=float, default=15.0)
    parser.add_argument("--stride-frames", type=int, default=60)
    parser.add_argument("--display", action="store_true",
                        help="Abre janela OpenCV com overlay (não-headless)")
    parser.add_argument("--no-picamera", action="store_true",
                        help="Usa cv2.VideoCapture(0) em vez de picamera2")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override do threshold MLP (padrão: inference_config.json)")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--danger-output-dir",
        default="DETECCAO_DANGER",
        help="Pasta para vídeos de incidente (relativa ao diretório do script se não for absoluta)",
    )
    parser.add_argument(
        "--danger-pre-roll-sec",
        type=float,
        default=3.0,
        help="Pré-roll em RAM antes do gatilho voted=1 (segundos)",
    )
    parser.add_argument(
        "--danger-post-roll-sec",
        type=float,
        default=6.0,
        help="Continua gravando após voted=0 (segundos)",
    )
    parser.add_argument(
        "--danger-cooldown-sec",
        type=float,
        default=30.0,
        help="Após fechar o clipe, não inicia novo arquivo por este tempo (segundos)",
    )
    parser.add_argument(
        "--no-danger-record",
        action="store_true",
        help="Desativa gravação FSM de incidentes DANGER",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # --- Init engine ---
    inference = EdgeOptimizedInference(artifacts_dir=args.model_dir)
    if args.threshold is not None:
        inference.threshold = args.threshold
    logger.info(
        f"MLP carregado: {inference.model_type}, threshold={inference.threshold:.4f}, "
        f"{len(inference.feature_names)} features"
    )

    if inference.feature_names != FEATURE_NAMES_15:
        logger.warning(
            "Ordem de features do inference_config.json difere de FEATURE_NAMES_15. "
            f"Config: {inference.feature_names}"
        )

    rules = BlinkRuleEngine()
    guardrails = InferenceGuardrails()

    # --- Init extractor + calibrator + window ---
    backend = ONNXFaceMeshBackend(
        detector_path=args.detector,
        mesh_path=args.mesh,
    )
    extractor = RealTimeFeatureExtractor(
        backend=backend,
        config=RTExtractorConfig(fps=args.fps),
    )
    calibrator = RTSubjectCalibrator(
        config=CalibrationConfig(
            fps=args.fps,
            search_sec=args.warmup_sec,
            baseline_sec=args.baseline_sec,
        )
    )
    window = OnlineWindowFactory(
        config=RTWindowConfig(
            fps=args.fps,
            window_sec=args.window_sec,
            stride_infer=args.stride_frames,
        )
    )

    # --- Câmera ---
    cam = CameraBackend(
        width=args.width,
        height=args.height,
        fps=args.fps,
        use_picamera=not args.no_picamera,
    )

    danger_out = Path(args.danger_output_dir)
    if not danger_out.is_absolute():
        danger_out = HERE / danger_out
    danger_recorder = DangerVideoRecorder(
        output_dir=danger_out,
        fps=args.fps,
        frame_size=(args.width, args.height),
        pre_roll_sec=args.danger_pre_roll_sec,
        post_roll_sec=args.danger_post_roll_sec,
        cooldown_sec=args.danger_cooldown_sec,
        enabled=not args.no_danger_record,
    )
    if danger_recorder.enabled:
        logger.info(
            "Gravação DANGER ativa: dir=%s pré=%.1fs pós=%.1fs cooldown=%.1fs (gatilho voted=1)",
            danger_out,
            args.danger_pre_roll_sec,
            args.danger_post_roll_sec,
            args.danger_cooldown_sec,
        )
    else:
        logger.info("Gravação DANGER desativada (--no-danger-record).")

    # --- Sinais ---
    stop = {"flag": False}

    def _sigint(*_):
        logger.info("SIGINT recebido — encerrando")
        stop["flag"] = True

    signal.signal(signal.SIGINT, _sigint)
    signal.signal(signal.SIGTERM, _sigint)

    # --- Loop principal ---
    logger.info("Iniciando loop. Warm-up ~%.0fs antes da primeira inferência.",
                args.warmup_sec + args.window_sec)

    last_log = time.monotonic()
    frames_seen = 0
    frames_in_window = 0
    predictions = 0
    prev_warmup_pct = -1
    perclos_baseline_set = False
    last_voted = 0

    try:
        while not stop["flag"]:
            frame = cam.read()
            if frame is None:
                time.sleep(0.01)
                continue

            frames_seen += 1
            frames_in_window += 1
            # Cópia antes do HUD — vídeo salvo sem overlay
            f_clean = frame.copy()

            feats_frame = extractor.process_frame(frame)
            cal_frame = calibrator.push(feats_frame)

            # Durante warm-up, cal_frame é None — apenas loga progresso
            if cal_frame is None:
                pct = int(calibrator.warmup_progress * 100)
                if pct != prev_warmup_pct and pct % 10 == 0:
                    logger.info(f"Warm-up: {pct}%")
                    prev_warmup_pct = pct

                if args.display:
                    _draw_hud(frame, feats_frame, calibrator, None, None)
                    cv2.imshow("SALTE TEV8", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("c") and calibrator.force_calibrate():
                        logger.info("Calibração forçada.")
                danger_recorder.on_frame(f_clean, time.monotonic(), last_voted)
                continue

            # Primeira vez que a calibração termina: seta baseline PERCLOS
            if calibrator.is_calibrated and not perclos_baseline_set:
                b = calibrator.baseline
                if b is not None and b.is_valid:
                    window.set_perclos_baseline(b.ear_mean)
                    logger.info(
                        f"Calibrado. ear_mean={b.ear_mean:.3f} "
                        f"ear_std={b.ear_std:.3f} "
                        f"mar_mean={b.mar_mean:.3f} mar_std={b.mar_std:.3f}"
                    )
                perclos_baseline_set = True

            feats_dict = window.push(cal_frame)

            if feats_dict is not None:
                vec15 = build_feature_vector(feats_dict)

                iv = guardrails.validate_input(vec15)
                if not iv.valid:
                    logger.warning(f"Input rejeitado: {iv.reason}")
                    danger_recorder.on_frame(f_clean, time.monotonic(), last_voted)
                    continue

                rules_result = rules.evaluate(vec15)
                mlp_label, mlp_conf = inference.predict(vec15)

                # Fusão: max (rules, mlp) — nunca reduz alerta
                final_label = max(rules_result["label"], mlp_label)
                voted = guardrails.temporal_vote(final_label)
                last_voted = int(voted)

                predictions += 1
                logger.info(
                    "[%d] MLP=%d (%.3f) | RULES=%s %s | FINAL=%s (voted=%d)",
                    predictions,
                    mlp_label, mlp_conf,
                    rules_result["level"],
                    rules_result["alerts"] or "-",
                    "DANGER" if final_label == 1 else "SAFE",
                    voted,
                )

                if args.display:
                    _draw_hud(frame, feats_frame, calibrator, feats_dict, {
                        "label": final_label,
                        "mlp_conf": mlp_conf,
                        "rules_level": rules_result["level"],
                    })

            if args.display:
                if feats_dict is None:
                    _draw_hud(frame, feats_frame, calibrator, None, None)
                cv2.imshow("SALTE TEV8", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c") and calibrator.force_calibrate():
                    logger.info("Calibração forçada.")

            # Health log a cada 10s
            now = time.monotonic()
            elapsed = now - last_log
            if elapsed > 10.0:
                fps_now = frames_in_window / elapsed
                logger.info(
                    f"health: {frames_seen}f total / {predictions}pred "
                    f"({fps_now:.1f} FPS na última janela)"
                )
                last_log = now
                frames_in_window = 0

            danger_recorder.on_frame(f_clean, time.monotonic(), last_voted)

    finally:
        danger_recorder.close()
        cam.close()
        if args.display:
            cv2.destroyAllWindows()

    return 0


# --- HUD opcional ---------------------------------------------------------


def _draw_hud(frame, feats_frame, calibrator, feats_dict, pred) -> None:
    """Overlay simples no frame (só no modo --display)."""
    h, w = frame.shape[:2]

    txt_lines = []
    if not calibrator.is_calibrated:
        txt_lines.append(f"WARMUP {calibrator.warmup_progress * 100:.0f}%")
    else:
        b = calibrator.baseline
        txt_lines.append(f"CALIB ear={b.ear_mean:.2f}+-{b.ear_std:.3f}")

    if feats_frame.face_detected:
        txt_lines.append(
            f"EAR={feats_frame.ear_avg:.3f} MAR={feats_frame.mar:.3f}"
        )
    else:
        txt_lines.append("NO FACE")

    if pred is not None:
        state = "DANGER" if pred["label"] == 1 else "SAFE"
        color = (0, 0, 255) if pred["label"] == 1 else (0, 200, 0)
        cv2.rectangle(frame, (0, 0), (w, 40), color, -1)
        cv2.putText(frame, f"{state}  p={pred['mlp_conf']:.2f}  "
                           f"rules={pred['rules_level']}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)

    y = 60
    for line in txt_lines:
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        y += 22


if __name__ == "__main__":
    sys.exit(main())
