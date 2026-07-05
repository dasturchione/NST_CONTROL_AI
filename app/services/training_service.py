"""Manages YOLO training runs as a background subprocess (dev tooling).

A single training run at a time is supported. Output is streamed into an
in-memory ring buffer so the dashboard can poll it. This lives outside the
request/response cycle because training takes minutes to hours.
"""

import subprocess
import sys
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

from loguru import logger

from app.core.config import BASE_DIR
from app.core.config import settings
from app.core.exceptions import AppError
from app.schemas.annotation import TrainRequest
from app.schemas.annotation import TrainStatus

_TRAIN_SCRIPT = BASE_DIR / "scripts" / "train_yolo.py"
_WEIGHTS = BASE_DIR / "models" / "weights" / "meter_yolo.pt"
_LOG_CAPACITY = 500


class TrainingBusyError(AppError):
    """Raised when a training run is already in progress."""

    status_code = 409
    message = "A training run is already in progress."


class TrainingService:
    """Starts and monitors a single YOLO training subprocess."""

    def __init__(self) -> None:
        self._process: subprocess.Popen[str] | None = None
        self._log: deque[str] = deque(maxlen=_LOG_CAPACITY)
        self._state = "idle"
        self._started_at: str | None = None
        self._returncode: int | None = None
        self._lock = threading.Lock()

    def start(self, request: TrainRequest) -> TrainStatus:
        """Launch a training run.

        Raises:
            TrainingBusyError: If a run is already active.
        """

        with self._lock:
            if self._state == "running":
                raise TrainingBusyError()

            cmd = [
                sys.executable,
                "-X",
                "utf8",
                str(_TRAIN_SCRIPT),
                "--model",
                request.model,
                "--epochs",
                str(request.epochs),
                "--imgsz",
                str(request.imgsz),
                "--batch",
                str(request.batch),
                "--device",
                request.device,
            ]

            self._log.clear()
            self._state = "running"
            self._returncode = None
            self._started_at = datetime.now().isoformat(timespec="seconds")
            self._append(f"$ {' '.join(cmd)}")

            self._process = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            logger.info("Training started (pid={})", self._process.pid)

        threading.Thread(target=self._pump, daemon=True).start()
        return self.status()

    def stop(self) -> TrainStatus:
        """Terminate the current training run, if any."""

        with self._lock:
            if self._process and self._state == "running":
                self._process.terminate()
                self._append("[terminated by user]")
                logger.warning("Training terminated by user")
        return self.status()

    def status(self) -> TrainStatus:
        """Return the current training state and recent log lines."""

        return TrainStatus(
            state=self._state,
            returncode=self._returncode,
            started_at=self._started_at,
            weights_ready=_WEIGHTS.is_file(),
            log=list(self._log),
        )

    # --- internal -------------------------------------------------------

    def _pump(self) -> None:
        """Read subprocess output until it exits (runs in a worker thread)."""

        process = self._process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            self._append(line.rstrip("\n"))
        code = process.wait()
        with self._lock:
            self._returncode = code
            self._state = "finished" if code == 0 else "failed"
            self._append(f"[process exited with code {code}]")
        logger.info("Training finished (code={})", code)

    def _append(self, line: str) -> None:
        self._log.append(line)


# Module-level singleton: training state must persist across requests.
_service: TrainingService | None = None


def get_training_service() -> TrainingService:
    """Return the process-wide :class:`TrainingService` singleton."""

    global _service
    if _service is None:
        _service = TrainingService()
    return _service
