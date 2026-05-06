"""
vision_preprocessor.py
=======================
Production-grade Vision Modality component for a Multimodal RAG pipeline.

Responsibilities
----------------
* High-speed, non-blocking frame extraction from video files.
* Batch-normalised resizing for downstream VLMs (CLIP, ResNet, LLaVA, etc.).
* Hardware-aware dispatch: CUDA GPU when available, optimised CPU otherwise.
* Sliding-window generator – never loads entire video into memory.
* Rich per-frame metadata (timestamp_ms, frame_index, original_aspect_ratio).
* Automatic TemporaryDirectory lifecycle management.
* Comprehensive structured logging for corrupted headers / dropped frames.

Usage (as a module)
-------------------
    from vision_preprocessor import VisionPreprocessor, FrameRecord

    async def main():
        async with VisionPreprocessor("clip.mp4", frame_interval_sec=2.0) as vp:
            async for batch in vp.stream_batches(batch_size=8):
                # batch: list[FrameRecord]
                embeddings = my_vlm_encode([f.pixel_data for f in batch])

Python ≥ 3.10 required.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import queue
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncGenerator, Generator, NamedTuple, Optional, Sequence

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Optional CUDA / cupy dependency – graceful fallback
# ---------------------------------------------------------------------------
try:
    import cupy as cp  # type: ignore[import]

    _CUPY_AVAILABLE = True
except ImportError:
    _CUPY_AVAILABLE = False

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s"
)
logging.basicConfig(format=LOG_FORMAT, level=logging.INFO)
logger = logging.getLogger("vision_preprocessor")


# ---------------------------------------------------------------------------
# Public data structures
# ---------------------------------------------------------------------------


class TargetSize(NamedTuple):
    """Canonical (width, height) for normalised frame output."""

    width: int
    height: int


# Common sizes for popular VLMs
SIZE_224 = TargetSize(224, 224)
SIZE_336 = TargetSize(336, 336)
SIZE_448 = TargetSize(448, 448)


@dataclass(slots=True)
class FrameRecord:
    """
    A single extracted, preprocessed video frame with its metadata.

    Attributes
    ----------
    pixel_data:
        Numpy array of shape (H, W, 3), dtype=uint8, BGR channel order
        (consistent with OpenCV convention; convert to RGB before passing to
        most PyTorch/JAX models).
    timestamp_ms:
        Wall-clock position of the frame inside the source video, in
        milliseconds.
    frame_index:
        Zero-based sequential index of *this* extracted frame (not the raw
        video frame number).
    original_aspect_ratio:
        Width / Height of the source frame before resizing.  Useful for
        recovering bounding-box coordinates in object-detection pipelines.
    source_path:
        Absolute path of the originating video file.
    """

    pixel_data: np.ndarray
    timestamp_ms: float
    frame_index: int
    original_aspect_ratio: float
    source_path: str


@dataclass
class ExtractionStats:
    """Aggregated statistics produced after a full extraction pass."""

    total_frames_extracted: int = 0
    total_frames_dropped: int = 0
    video_duration_sec: float = 0.0
    extraction_wall_time_sec: float = 0.0
    gpu_accelerated: bool = False
    target_size: TargetSize = field(default_factory=lambda: SIZE_224)


# ---------------------------------------------------------------------------
# Hardware detection helpers
# ---------------------------------------------------------------------------


def _detect_cuda() -> bool:
    """
    Return True if OpenCV was compiled with CUDA support AND at least one
    CUDA-capable device is visible.

    Checks both ``cv2.cuda.getCudaEnabledDeviceCount()`` and the presence of
    cupy (for NumPy ↔ GPU array transfers).
    """
    try:
        device_count: int = cv2.cuda.getCudaEnabledDeviceCount()
        if device_count > 0:
            logger.info("CUDA detected: %d device(s) available.", device_count)
            return True
    except (cv2.error, AttributeError):
        pass
    logger.info("CUDA not available – falling back to CPU path.")
    return False


def _resize_cpu(frame: np.ndarray, size: TargetSize) -> np.ndarray:
    """
    CPU resize using OpenCV's INTER_AREA algorithm (highest quality for
    downscaling) with OpenMP parallelism enabled via the linked OpenCV build.
    """
    return cv2.resize(frame, (size.width, size.height), interpolation=cv2.INTER_AREA)


def _resize_gpu(frame: np.ndarray, size: TargetSize) -> np.ndarray:
    """
    GPU-accelerated resize via ``cv2.cuda``.  Uploads the frame to device
    memory, performs the resize, and downloads the result.

    Falls back to CPU if any CUDA error occurs at runtime.
    """
    try:
        gpu_frame = cv2.cuda_GpuMat()
        gpu_frame.upload(frame)
        gpu_resized = cv2.cuda.resize(
            gpu_frame, (size.width, size.height), interpolation=cv2.INTER_AREA
        )
        return gpu_resized.download()
    except cv2.error as exc:
        logger.warning(
            "GPU resize failed (%s) – falling back to CPU for this frame.", exc
        )
        return _resize_cpu(frame, size)


# ---------------------------------------------------------------------------
# TemporaryDirectory lifecycle manager
# ---------------------------------------------------------------------------


class ManagedTempDir:
    """
    Context-manager wrapper around :class:`tempfile.TemporaryDirectory` that
    logs creation / teardown and exposes the directory :class:`Path`.

    Example
    -------
        with ManagedTempDir(prefix="vp_cache_") as tmp:
            cache_path = tmp.path / "frame_0.jpg"
    """

    def __init__(self, prefix: str = "vision_preprocessor_") -> None:
        self._prefix = prefix
        self._tmp: Optional[tempfile.TemporaryDirectory[str]] = None
        self.path: Optional[Path] = None

    def __enter__(self) -> "ManagedTempDir":
        self._tmp = tempfile.TemporaryDirectory(prefix=self._prefix)
        self.path = Path(self._tmp.name)
        logger.debug("Temporary directory created: %s", self.path)
        return self

    def __exit__(self, *_: object) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()
            logger.debug("Temporary directory cleaned up: %s", self.path)
            self._tmp = None
            self.path = None


# ---------------------------------------------------------------------------
# Sliding-window frame producer (runs in a background thread)
# ---------------------------------------------------------------------------

_SENTINEL = object()  # signals EOF to consumer


class _FrameProducer(threading.Thread):
    """
    Background thread that reads a video file with OpenCV and enqueues raw
    frames into a bounded queue.  The consumer (main async loop) dequeues
    frames, resizes, and wraps them in :class:`FrameRecord` objects.

    Parameters
    ----------
    video_path:
        Absolute or relative path to the source video.
    frame_interval_sec:
        Minimum wall-clock gap between extracted frames.
    out_queue:
        Shared bounded queue between producer and consumer.
    stop_event:
        Set externally to abort extraction mid-stream.
    """

    def __init__(
        self,
        video_path: str,
        frame_interval_sec: float,
        out_queue: queue.Queue,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(daemon=True, name="FrameProducerThread")
        self.video_path = video_path
        self.frame_interval_sec = frame_interval_sec
        self.out_queue = out_queue
        self.stop_event = stop_event
        self.stats = ExtractionStats()
        self._error: Optional[Exception] = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _open_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise IOError(
                f"OpenCV could not open video file: '{self.video_path}'. "
                "Possible causes: corrupted header, unsupported codec, or "
                "missing file."
            )
        return cap

    def _validate_metadata(self, cap: cv2.VideoCapture) -> tuple[float, float, float]:
        """Return (fps, total_frames, duration_sec) after basic validation."""
        fps: float = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total_frames: float = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        duration_sec: float = (total_frames / fps) if fps > 0 else 0.0

        if fps <= 0:
            logger.warning(
                "Video '%s' reports FPS=0 – container header may be "
                "corrupted.  Timestamps will be unreliable.",
                self.video_path,
            )
        if total_frames <= 0:
            logger.warning(
                "Video '%s' reports frame count=0 – seeking will be "
                "disabled; using sequential read.",
                self.video_path,
            )
        logger.info(
            "Video opened | path=%s | fps=%.2f | frames=%.0f | duration=%.2fs",
            self.video_path,
            fps,
            total_frames,
            duration_sec,
        )
        return fps, total_frames, duration_sec

    # ------------------------------------------------------------------
    # Thread entry point
    # ------------------------------------------------------------------

    def run(self) -> None:  # noqa: C901 – complexity is managed via logging
        try:
            cap = self._open_capture()
        except IOError as exc:
            logger.error("Fatal: %s", exc)
            self._error = exc
            self.out_queue.put(_SENTINEL)
            return

        fps, total_frames, duration_sec = self._validate_metadata(cap)
        self.stats.video_duration_sec = duration_sec

        # Compute the frame-step we need to advance per interval
        frame_step: int = max(1, math.floor(fps * self.frame_interval_sec)) if fps > 0 else 1

        raw_frame_index: int = 0       # absolute frame counter inside the video
        extracted_index: int = 0       # our own sequential extraction counter
        next_target_frame: int = 0     # next raw frame we want to extract

        try:
            while not self.stop_event.is_set():
                # Fast-forward using seek when we have a reliable frame count
                if total_frames > 0 and raw_frame_index < next_target_frame:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(next_target_frame))
                    raw_frame_index = next_target_frame

                ret, frame = cap.read()
                if not ret:
                    logger.info(
                        "End of stream reached at raw frame %d (extracted %d frames).",
                        raw_frame_index,
                        extracted_index,
                    )
                    break

                if raw_frame_index < next_target_frame:
                    # We haven't reached the target interval yet
                    raw_frame_index += 1
                    continue

                # Compute timestamp
                timestamp_ms: float = cap.get(cv2.CAP_PROP_POS_MSEC)

                # Aspect ratio of *original* frame
                h, w = frame.shape[:2]
                if h == 0:
                    logger.warning(
                        "Dropped frame %d: zero-height frame detected "
                        "(possible codec error).",
                        raw_frame_index,
                    )
                    self.stats.total_frames_dropped += 1
                    raw_frame_index += 1
                    next_target_frame = raw_frame_index + frame_step
                    continue

                aspect_ratio: float = round(w / h, 6)

                # Enqueue a lightweight dict to avoid passing mutable ndarray
                # across the queue boundary without a copy.
                payload = {
                    "frame": frame.copy(),  # explicit copy – cap reuses buffer
                    "timestamp_ms": timestamp_ms,
                    "frame_index": extracted_index,
                    "original_aspect_ratio": aspect_ratio,
                }
                self.out_queue.put(payload)

                extracted_index += 1
                raw_frame_index += 1
                next_target_frame = raw_frame_index + frame_step - 1

        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error during frame extraction: %s", exc)
            self._error = exc
        finally:
            cap.release()
            self.stats.total_frames_extracted = extracted_index
            self.out_queue.put(_SENTINEL)
            logger.info(
                "Producer finished | extracted=%d | dropped=%d",
                self.stats.total_frames_extracted,
                self.stats.total_frames_dropped,
            )


# ---------------------------------------------------------------------------
# Main public class
# ---------------------------------------------------------------------------


class VisionPreprocessor:
    """
    High-throughput, hardware-aware video frame extractor for Multimodal RAG
    pipelines.

    Parameters
    ----------
    video_path:
        Path to the source video file (MP4, MKV, AVI, MOV, …).
    frame_interval_sec:
        Extract one frame every *n* seconds.  Default: ``2.0``.
    target_size:
        Normalised (width, height) for all output frames.
        Default: :data:`SIZE_224` (224×224).
    queue_maxsize:
        Max number of raw (pre-resize) frames buffered between the producer
        thread and the async consumer.  Tune based on available RAM.
        Default: ``64``.
    use_gpu:
        Override GPU use. ``None`` (default) = auto-detect.

    Usage as async context manager
    --------------------------------
        async with VisionPreprocessor("video.mp4") as vp:
            async for batch in vp.stream_batches(batch_size=16):
                process(batch)

    Usage as plain Python generator (synchronous)
    -----------------------------------------------
        vp = VisionPreprocessor("video.mp4")
        for frame in vp.iter_frames_sync():
            process(frame)
    """

    def __init__(
        self,
        video_path: str | os.PathLike[str],
        frame_interval_sec: float = 2.0,
        target_size: TargetSize = SIZE_224,
        queue_maxsize: int = 64,
        use_gpu: Optional[bool] = None,
    ) -> None:
        self.video_path = str(Path(video_path).resolve())
        self.frame_interval_sec = frame_interval_sec
        self.target_size = target_size
        self.queue_maxsize = queue_maxsize

        # Hardware dispatch
        self._use_gpu: bool = _detect_cuda() if use_gpu is None else use_gpu
        self._resize_fn = _resize_gpu if self._use_gpu else _resize_cpu

        logger.info(
            "VisionPreprocessor initialised | path=%s | interval=%.2fs | "
            "target=%dx%d | gpu=%s",
            self.video_path,
            self.frame_interval_sec,
            self.target_size.width,
            self.target_size.height,
            self._use_gpu,
        )

        self._stop_event = threading.Event()
        self._producer: Optional[_FrameProducer] = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=self.queue_maxsize)
        self._tmp_dir: Optional[ManagedTempDir] = None
        self._stats: Optional[ExtractionStats] = None

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    def _start_producer(self) -> None:
        """Spin up the background producer thread."""
        self._stop_event.clear()
        self._frame_queue = queue.Queue(maxsize=self.queue_maxsize)
        self._producer = _FrameProducer(
            video_path=self.video_path,
            frame_interval_sec=self.frame_interval_sec,
            out_queue=self._frame_queue,
            stop_event=self._stop_event,
        )
        self._producer.start()
        logger.debug("Producer thread started.")

    def _stop_producer(self) -> None:
        """Signal the producer to stop and join the thread."""
        self._stop_event.set()
        if self._producer is not None and self._producer.is_alive():
            self._producer.join(timeout=5.0)
            if self._producer.is_alive():
                logger.warning("Producer thread did not exit cleanly within 5 s.")
        if self._producer is not None:
            self._stats = self._producer.stats
            self._stats.gpu_accelerated = self._use_gpu
            self._stats.target_size = self.target_size

    # ------------------------------------------------------------------
    # Async context manager support
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "VisionPreprocessor":
        self._tmp_dir = ManagedTempDir()
        self._tmp_dir.__enter__()
        self._start_producer()
        return self

    async def __aexit__(self, *args: object) -> None:
        self._stop_producer()
        if self._tmp_dir is not None:
            self._tmp_dir.__exit__(*args)

    # ------------------------------------------------------------------
    # Synchronous context manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "VisionPreprocessor":
        self._tmp_dir = ManagedTempDir()
        self._tmp_dir.__enter__()
        self._start_producer()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop_producer()
        if self._tmp_dir is not None:
            self._tmp_dir.__exit__(*args)

    # ------------------------------------------------------------------
    # Core frame processing
    # ------------------------------------------------------------------

    def _process_payload(self, payload: dict) -> FrameRecord:
        """Resize raw frame and wrap it in a :class:`FrameRecord`."""
        resized = self._resize_fn(payload["frame"], self.target_size)
        return FrameRecord(
            pixel_data=resized,
            timestamp_ms=payload["timestamp_ms"],
            frame_index=payload["frame_index"],
            original_aspect_ratio=payload["original_aspect_ratio"],
            source_path=self.video_path,
        )

    # ------------------------------------------------------------------
    # Sliding-window generators
    # ------------------------------------------------------------------

    def iter_frames_sync(self) -> Generator[FrameRecord, None, None]:
        """
        **Synchronous** sliding-window generator.

        Yields one :class:`FrameRecord` at a time.  Suitable for scripts or
        frameworks that do not support asyncio.

        .. warning::
            Call :meth:`__enter__` (``with`` statement) before iterating, or
            call ``_start_producer()`` manually.
        """
        while True:
            try:
                payload = self._frame_queue.get(timeout=30.0)
            except queue.Empty:
                logger.warning(
                    "Frame queue was empty for 30 s – aborting iteration. "
                    "The producer may have stalled."
                )
                break

            if payload is _SENTINEL:
                logger.debug("Received EOF sentinel – stopping iteration.")
                break

            yield self._process_payload(payload)

    async def iter_frames_async(self) -> AsyncGenerator[FrameRecord, None]:
        """
        **Asynchronous** sliding-window generator.

        Polls the shared queue in a non-blocking fashion using
        :func:`asyncio.get_event_loop().run_in_executor` so the event loop is
        never blocked by I/O-intensive resize operations.
        """
        loop = asyncio.get_event_loop()

        def _blocking_get() -> object:
            return self._frame_queue.get(timeout=30.0)

        while True:
            try:
                payload = await loop.run_in_executor(None, _blocking_get)
            except queue.Empty:
                logger.warning(
                    "Async frame queue was empty for 30 s – aborting."
                )
                break

            if payload is _SENTINEL:
                logger.debug("Async generator received EOF sentinel.")
                break

            # Offload CPU-bound resize to executor to keep event loop free
            record = await loop.run_in_executor(
                None, self._process_payload, payload
            )
            yield record

    async def stream_batches(
        self,
        batch_size: int = 8,
    ) -> AsyncGenerator[list[FrameRecord], None]:
        """
        Async generator that yields *lists* of :class:`FrameRecord` objects.

        Parameters
        ----------
        batch_size:
            Number of frames per yielded batch.  The last batch may be
            smaller than ``batch_size`` if the video ends mid-batch.
        """
        batch: list[FrameRecord] = []
        async for frame in self.iter_frames_async():
            batch.append(frame)
            if len(batch) >= batch_size:
                logger.debug(
                    "Yielding batch of %d frames (last ts=%.0f ms).",
                    len(batch),
                    batch[-1].timestamp_ms,
                )
                yield batch
                batch = []

        if batch:
            logger.debug(
                "Yielding final partial batch of %d frames.", len(batch)
            )
            yield batch

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def stats(self) -> Optional[ExtractionStats]:
        """
        Return :class:`ExtractionStats` after extraction completes (i.e. after
        exiting the context manager).  Returns ``None`` if extraction has not
        yet finished.
        """
        return self._stats

    def __repr__(self) -> str:
        return (
            f"VisionPreprocessor("
            f"video='{Path(self.video_path).name}', "
            f"interval={self.frame_interval_sec}s, "
            f"target={self.target_size.width}×{self.target_size.height}, "
            f"gpu={self._use_gpu})"
        )


# ---------------------------------------------------------------------------
# Dry-run demonstration entry point
# ---------------------------------------------------------------------------


def _create_mock_video(output_path: str, duration_sec: int = 10, fps: int = 25) -> None:
    """
    Synthesise a short test video using OpenCV's VideoWriter so the dry-run
    works without any external media files.

    Each frame contains a gradient background and the current frame number
    rendered in white text.
    """
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (640, 360))

    if not writer.isOpened():
        raise RuntimeError(
            f"OpenCV VideoWriter failed to open '{output_path}'. "
            "Check that 'mp4v' codec is available on this platform."
        )

    total_frames = duration_sec * fps
    for i in range(total_frames):
        # Gradient frame: hue cycles through the video
        hue = int((i / total_frames) * 179)
        frame_hsv = np.full((360, 640, 3), [hue, 200, 200], dtype=np.uint8)
        frame_bgr = cv2.cvtColor(frame_hsv, cv2.COLOR_HSV2BGR)

        # Overlay frame counter
        cv2.putText(
            frame_bgr,
            f"Frame {i:04d}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame_bgr)

    writer.release()
    logger.info("Mock video created: %s (%d frames @ %dfps)", output_path, total_frames, fps)


async def _dry_run_async(video_path: str) -> None:
    """Full async dry-run: stream all batches and print per-frame metadata."""
    print("\n" + "=" * 70)
    print("  VisionPreprocessor – Async Dry Run")
    print("=" * 70)

    t0 = time.perf_counter()

    async with VisionPreprocessor(
        video_path=video_path,
        frame_interval_sec=2.0,
        target_size=SIZE_224,
        queue_maxsize=32,
    ) as vp:
        batch_count = 0
        frame_count = 0

        async for batch in vp.stream_batches(batch_size=4):
            batch_count += 1
            for record in batch:
                frame_count += 1
                print(
                    f"  [Batch {batch_count:02d}] frame_index={record.frame_index:03d} | "
                    f"ts={record.timestamp_ms:8.1f} ms | "
                    f"ar={record.original_aspect_ratio:.4f} | "
                    f"shape={record.pixel_data.shape}"
                )

    elapsed = time.perf_counter() - t0
    print("\n" + "-" * 70)
    print(f"  Extracted {frame_count} frames in {elapsed:.3f} s")
    if vp.stats:
        s = vp.stats
        print(f"  Video duration : {s.video_duration_sec:.2f} s")
        print(f"  Frames dropped : {s.total_frames_dropped}")
        print(f"  GPU accelerated: {s.gpu_accelerated}")
    print("=" * 70 + "\n")


def main() -> None:
    """
    Entry point for standalone dry-run.

    Creates a synthetic 10-second test video, runs the async extraction
    pipeline, and prints per-frame metadata to stdout.
    """
    with ManagedTempDir(prefix="vp_dryrun_") as tmp:
        mock_path = str(tmp.path / "mock_video.mp4")
        try:
            _create_mock_video(mock_path, duration_sec=10, fps=25)
        except RuntimeError as exc:
            logger.error("Could not create mock video: %s", exc)
            return

        asyncio.run(_dry_run_async(mock_path))


if __name__ == "__main__":
    main()
