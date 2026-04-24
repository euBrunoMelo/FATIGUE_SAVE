"""
Gravador de incidentes DANGER com FSM para edge (baixo desgaste de SD).

Estados:
  MONITORING   — ring buffer em RAM (pré-roll), sem escrita em disco
  RECORDING_ACTIVE — gravação contínua enquanto voted==1
  POST_ROLL    — continua gravando após voted==0 por um período fixo
  COOLDOWN     — não abre novo arquivo; mantém ring buffer para o próximo ciclo

Gatilho: voted == 1 (saída estável do InferenceGuardrails.temporal_vote).
"""

from __future__ import annotations

import logging
import time
from collections import deque
from enum import Enum, auto
from pathlib import Path
from typing import Deque, Optional

import cv2
import numpy as np


class RecorderState(Enum):
    MONITORING = auto()
    RECORDING_ACTIVE = auto()
    POST_ROLL = auto()
    COOLDOWN = auto()


class DangerVideoRecorder:
    """
    FSM dedicada ao gravador: pré-roll em RAM, pós-roll e cooldown configuráveis.
    """

    def __init__(
        self,
        output_dir: Path,
        fps: int,
        frame_size: tuple[int, int],
        pre_roll_sec: float = 3.0,
        post_roll_sec: float = 6.0,
        cooldown_sec: float = 30.0,
        enabled: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.fps = max(1, int(fps))
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))  # (width, height)
        self.pre_roll_sec = float(pre_roll_sec)
        self.post_roll_sec = float(post_roll_sec)
        self.cooldown_sec = float(cooldown_sec)
        self.enabled = enabled

        self._log = logging.getLogger("SALTE.danger_recorder")
        self.pre_roll_frames = max(1, int(round(self.pre_roll_sec * self.fps)))
        self.state = RecorderState.MONITORING
        self._buffer: Deque[np.ndarray] = deque(maxlen=self.pre_roll_frames)
        self._writer: Optional[cv2.VideoWriter] = None
        self._current_path: Optional[Path] = None
        self._post_roll_end: Optional[float] = None
        self._cooldown_end: Optional[float] = None
        self._size_warned = False

    def close(self) -> None:
        """Libera VideoWriter ao encerrar o processo (ex.: SIGINT)."""
        self._release_writer()

    def _release_writer(self) -> None:
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception as e:
                self._log.warning("Erro ao liberar VideoWriter: %s", e)
            self._writer = None
            if self._current_path is not None:
                self._log.info("Gravação finalizada: %s", self._current_path)
            self._current_path = None
        self._post_roll_end = None

    def _frame_matches(self, frame_bgr: np.ndarray) -> bool:
        fh, fw = frame_bgr.shape[:2]
        ew, eh = self.frame_size
        if (fw, fh) != (ew, eh):
            if not self._size_warned:
                self._log.warning(
                    "Frame %dx%d difere do esperado %dx%d — ajuste --width/--height.",
                    fw, fh, ew, eh,
                )
                self._size_warned = True
            return False
        return True

    def _try_open_writer(self) -> Optional[cv2.VideoWriter]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        w, h = self.frame_size
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = self.output_dir / f"incidente_{stamp}"

        fourcc_mp4 = cv2.VideoWriter_fourcc(*"mp4v")
        path_mp4 = base.with_suffix(".mp4")
        writer = cv2.VideoWriter(str(path_mp4), fourcc_mp4, float(self.fps), (w, h))
        if writer.isOpened():
            self._current_path = path_mp4
            self._log.info("VideoWriter aberto (mp4v): %s", path_mp4)
            return writer
        writer.release()

        fourcc_avi = cv2.VideoWriter_fourcc(*"XVID")
        path_avi = base.with_suffix(".avi")
        writer = cv2.VideoWriter(str(path_avi), fourcc_avi, float(self.fps), (w, h))
        if writer.isOpened():
            self._current_path = path_avi
            self._log.info("VideoWriter aberto (XVID fallback): %s", path_avi)
            return writer
        writer.release()
        self._log.error(
            "Falha ao abrir VideoWriter (tentativas mp4v e XVID). "
            "Verifique codecs OpenCV no dispositivo."
        )
        return None

    def _start_recording(self, mono_t: float) -> None:
        writer = self._try_open_writer()
        if writer is None:
            self.state = RecorderState.MONITORING
            return
        self._writer = writer
        n_pre = 0
        for f in self._buffer:
            self._writer.write(f)
            n_pre += 1
        self._buffer.clear()
        self.state = RecorderState.RECORDING_ACTIVE
        self._log.info(
            "Incidente iniciado — pré-roll %d frames (~%.1fs) em %s",
            n_pre,
            n_pre / float(self.fps),
            self._current_path,
        )

    def _finish_incident(self, mono_t: float) -> None:
        self._release_writer()
        self.state = RecorderState.COOLDOWN
        self._cooldown_end = mono_t + self.cooldown_sec
        self._log.info(
            "Incidente encerrado — cooldown %.1fs (sem novas gravações até o fim).",
            self.cooldown_sec,
        )

    def on_frame(self, frame_bgr: np.ndarray, mono_t: float, voted_danger: int) -> None:
        """
        Atualiza a FSM a cada frame.

        Args:
            frame_bgr: BGR, idealmente cópia do frame da câmera antes de HUD/overlays.
            mono_t: time.monotonic().
            voted_danger: 0 ou 1 (temporal_vote).
        """
        if not self.enabled:
            return
        if not self._frame_matches(frame_bgr):
            return

        danger = voted_danger == 1
        f = np.ascontiguousarray(frame_bgr)

        # --- COOLDOWN: mantém ring buffer; suprime novo incidente ---
        if self.state == RecorderState.COOLDOWN:
            self._buffer.append(f)
            if self._cooldown_end is not None and mono_t >= self._cooldown_end:
                self._log.info("Cooldown encerrado — voltando ao monitoramento.")
                self.state = RecorderState.MONITORING
                self._cooldown_end = None
                if danger:
                    self._start_recording(mono_t)
                return
            if danger:
                self._log.debug(
                    "Alerta (voted=1) durante cooldown — gravação suprimida."
                )
            return

        # --- MONITORING ---
        if self.state == RecorderState.MONITORING:
            self._buffer.append(f)
            if danger:
                self._start_recording(mono_t)
            return

        # --- RECORDING_ACTIVE ---
        if self.state == RecorderState.RECORDING_ACTIVE:
            assert self._writer is not None
            try:
                self._writer.write(f)
            except Exception as e:
                self._log.error("Falha ao gravar frame: %s — abortando incidente.", e)
                self._release_writer()
                self.state = RecorderState.MONITORING
                return
            if not danger:
                self.state = RecorderState.POST_ROLL
                self._post_roll_end = mono_t + self.post_roll_sec
                self._log.info(
                    "Pós-roll iniciado (%.1fs após voted=0).", self.post_roll_sec
                )
            return

        # --- POST_ROLL ---
        if self.state == RecorderState.POST_ROLL:
            assert self._writer is not None
            try:
                self._writer.write(f)
            except Exception as e:
                self._log.error("Falha ao gravar frame: %s — abortando incidente.", e)
                self._release_writer()
                self.state = RecorderState.MONITORING
                return
            if danger:
                self.state = RecorderState.RECORDING_ACTIVE
                self._post_roll_end = None
                self._log.info(
                    "Re-alerta (voted=1) durante pós-roll — mesma gravação continua."
                )
            elif self._post_roll_end is not None and mono_t >= self._post_roll_end:
                self._finish_incident(mono_t)
            return
