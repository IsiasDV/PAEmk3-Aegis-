"""Integration module for Phase 7.

Wires all perception, recognition, and brain components together into a
single real-time loop with graceful degradation (if a device is missing,
the agent continues without it) and a clear status display.
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from brain.memory_brain import MemoryBrain
from core.config import Config
from core.event_bus import EventBus
from core.logging_setup import get_logger
from memory.db import MemoryDB
from perception.camera import Camera
from perception.keyboard import KeyboardInput
from perception.stt import Stt
from recognition.enrollment import EnrollmentManager
from recognition.face_detect import FaceDetector
from recognition.face_embed import FaceEmbedder
from recognition.identity_store import IdentityStore
from vision.scene_describer import SceneDescriber

logger = get_logger()


class IntegrationManager:
    """Orchestrates all Aegis components in a single real-time loop.

    Provides graceful degradation: if a device (camera, microphone, etc.)
    cannot be opened, the agent logs a warning and continues without it.
    """

    def __init__(self, cfg: Config, event_bus: EventBus, db: MemoryDB) -> None:
        self.cfg = cfg
        self.event_bus = event_bus
        self.db = db

        self.memory_brain: Optional[MemoryBrain] = None
        self.keyboard: Optional[KeyboardInput] = None
        self.stt: Optional[Stt] = None
        self.camera: Optional[Camera] = None
        self.describer: Optional[SceneDescriber] = None
        self.face_detector: Optional[FaceDetector] = None
        self.face_embedder: Optional[FaceEmbedder] = None
        self.identity_store: Optional[IdentityStore] = None
        self.enrollment: Optional[EnrollmentManager] = None

        self._components: dict[str, bool] = {}
        self._start_time: Optional[float] = None

    def _init_memory(self) -> None:
        self.memory_brain = MemoryBrain(self.event_bus, self.db)
        self.memory_brain.start()
    def status_line(self) -> str:
        """Return a one-line status summary of all components."""
        parts: list[str] = []
        for name, ok in self._components.items():
            marker = "OK " if ok else "---"
            parts.append(f"{name}:{marker}")
        if self._start_time is not None:
            elapsed = time.monotonic() - self._start_time
            parts.append(f"up:{elapsed:.0f}s")
        if self.camera is not None:
            parts.append(f"frames:{self.camera.frame_count}")
        if self.memory_brain is not None:
            parts.append(f"episodes:{self.memory_brain.episodic.description_count if hasattr(self.memory_brain.episodic, 'description_count') else 'n/a'}")
        return " | ".join(parts)

    def run(self, duration_seconds: Optional[float] = None) -> int:
        """Run the integration loop.

        Parameters
        ----------
        duration_seconds:
            If set, stop after this many seconds (used for soak tests).
            If None, run until the kill switch is pressed.
        """
        self._start_time = time.monotonic()
        print("Aegis integration running. Press q or Ctrl+C to stop.")
        print(f"[integration] status interval: 5s")
        print("-" * 60)

        last_status = self._start_time
        last_log = self._start_time

        try:
            while True:
                if self.keyboard is not None and not self.keyboard.running:
                    break

                now = time.monotonic()

                if now - last_status >= 5.0:
                    print(f"[status] {self.status_line()}")
                    last_status = now

                if now - last_log >= 30.0:
                    logger.info("Integration status: %s", self.status_line())
                    last_log = now

                if duration_seconds is not None and now - self._start_time >= duration_seconds:
                    print(f"[integration] soak test duration ({duration_seconds}s) reached.")
                    break

                time.sleep(0.1)

        except KeyboardInterrupt:
            print("\n[integration] Ctrl+C received — stopping.")

        finally:
            self.stop()
            print("[integration] stopped.")

        return 0

    def stop(self) -> None:
        """Stop all components gracefully."""
        if self.keyboard is not None:
            self.keyboard.stop()
        if self.stt is not None:
            self.stt.stop()
        if self.camera is not None:
            self.camera.stop()
        if self.memory_brain is not None:
            self.memory_brain.stop()
        self.db.commit()
        self.db.close()


    def _init_keyboard(self) -> None:
        kill_switch_key = str(self.cfg.get("keyboard.kill_switch_key", "q"))
        self.keyboard = KeyboardInput(self.event_bus, kill_switch_key=kill_switch_key)
        self.keyboard.start()

    def _init_stt(self) -> None:
        model_path = self.cfg.get("stt.model_path")
        if not model_path:
            raise RuntimeError("stt.model_path not set in config.yaml")
        self.stt = Stt(
            self.event_bus,
            model_path=str(model_path),
            sample_rate=int(self.cfg.get("microphone.sample_rate", 16000)),
            device_index=self.cfg.get("microphone.device_index"),
        )
        self.stt.start()

    def _init_camera(self) -> None:
        self.camera = Camera(
            self.event_bus,
            device_index=int(self.cfg.get("camera.index", 0)),
            width=int(self.cfg.get("camera.width", 640)),
            height=int(self.cfg.get("camera.height", 480)),
            fps=int(self.cfg.get("camera.fps", 15)),
            indicator_enabled=bool(self.cfg.get("camera.indicator_enabled", True)),
        )
        self.camera.start()

        self.describer = SceneDescriber(
            self.event_bus,
            use_vlm=bool(self.cfg.get("vision.use_vlm", False)),
        )
        self.event_bus.subscribe(
            "camera.frame", lambda ev: self.describer.describe(ev["frame"])
        )

        self._init_face_recognition()

    def _init_face_recognition(self) -> None:
        cascade_path = self.cfg.get("face.cascade_path")
        if not cascade_path:
            raise RuntimeError("face.cascade_path not set in config.yaml")
        self.face_detector = FaceDetector(cascade_path=str(cascade_path))
        self.face_detector.load()

        self.face_embedder = FaceEmbedder(
            confidence_threshold=float(self.cfg.get("face.recognition_threshold", 70.0))
        )

        store_path = self.cfg.get("face.identity_store")
        if not store_path:
            raise RuntimeError("face.identity_store not set in config.yaml")
        self.identity_store = IdentityStore(store_path=str(store_path))
        self.identity_store.load()

        embeddings_by_person: dict[str, list[np.ndarray]] = {}
        for person_id in self.identity_store.list_people():
            embeddings = self.identity_store.get_embeddings(person_id)
            images = [np.array(e, dtype=np.uint8) for e in embeddings if e]
            if images:
                embeddings_by_person[person_id] = images
        self.face_embedder.train(embeddings_by_person)

        self.event_bus.subscribe("camera.frame", self._on_camera_frame)

        self.enrollment = EnrollmentManager(
            self.identity_store, self.face_detector, self.face_embedder
        )

    def _on_camera_frame(self, event: dict) -> None:
        frame = event.get("frame")
        if frame is None or self.face_detector is None:
            return
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_detector.detect(gray)
            for face in faces:
                x, y, w, h = face["x"], face["y"], face["w"], face["h"]
                face_roi = gray[y : y + h, x : x + w]
                if self.face_embedder is not None and self.face_embedder.is_trained():
                    person_id, confidence = self.face_embedder.recognize(face_roi)
                    if person_id is not None:
                        logger.info(
                            "[face] recognized %s (confidence=%.1f)", person_id, confidence
                        )
                        self.event_bus.publish(
                            "face.recognized",
                            {
                                "person_id": person_id,
                                "confidence": confidence,
                                "box": [x, y, w, h],
                            },
                        )
                    else:
                        self.event_bus.publish(
                            "face.unknown",
                            {"box": [x, y, w, h], "confidence": confidence},
                        )
        except Exception as exc:
            logger.warning("[face] recognition error: %s", exc)

        self._components: dict[str, bool] = {}
        self._start_time: Optional[float] = None

    def initialize(self) -> None:
        """Initialize all components with graceful degradation."""
        self._try_start("memory", self._init_memory)
        self._try_start("keyboard", self._init_keyboard)
        self._try_start("stt", self._init_stt)
        self._try_start("camera", self._init_camera)

    def _try_start(self, name: str, fn) -> bool:
        """Try to initialize *fn*; log and record success/failure."""
        try:
            fn()
            self._components[name] = True
            logger.info("[integration] %s: OK", name)
            print(f"[integration] {name}: OK")
            return True
        except Exception as exc:
            self._components[name] = False
            logger.warning("[integration] %s: UNAVAILABLE (%s)", name, exc)
            print(f"[integration] {name}: UNAVAILABLE ({exc})")
            return False
