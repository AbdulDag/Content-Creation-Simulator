# Vision Preprocessor

> Production-grade **Vision Modality** component for a Multimodal RAG pipeline.

---

## Overview

`vision_preprocessor.py` is a self-contained Python 3.10+ module that provides
high-speed, non-blocking video frame extraction and preprocessing for downstream
Vision-Language Models (VLMs) such as CLIP, LLaVA, or ResNet.

---

## Features

| Capability | Detail |
|---|---|
| **Non-blocking extraction** | Threaded Producer-Consumer pattern – frame I/O runs in a daemon thread; the main async loop is never blocked |
| **Batch normalisation** | Resize to `224×224`, `336×336`, or custom `TargetSize` immediately on capture |
| **Hardware-aware** | Auto-detects CUDA via `cv2.cuda`; GPU resize path with CPU fallback |
| **Sliding-window generator** | `iter_frames_async()` / `iter_frames_sync()` – never loads the full video into RAM |
| **Batch streaming** | `stream_batches(batch_size=N)` yields `list[FrameRecord]` for efficient VLM batching |
| **Rich metadata** | Every `FrameRecord` carries `timestamp_ms`, `frame_index`, `original_aspect_ratio` |
| **Temp-dir management** | `ManagedTempDir` auto-cleans cached frames on exit |
| **Structured logging** | `logging` module throughout – corrupted headers, dropped frames, EOF signals |
| **Server-safe** | Uses `opencv-python-headless` – no display server required |

---

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

For GPU support (choose the correct CUDA variant):

```bash
pip install cupy-cuda12x   # or cupy-cuda11x
```

### Async usage (recommended)

```python
import asyncio
from vision_preprocessor import VisionPreprocessor, SIZE_336

async def run():
    async with VisionPreprocessor(
        "interview.mp4",
        frame_interval_sec=2.0,
        target_size=SIZE_336,
    ) as vp:
        async for batch in vp.stream_batches(batch_size=16):
            frames   = [f.pixel_data for f in batch]
            metadata = [(f.timestamp_ms, f.original_aspect_ratio) for f in batch]
            embeddings = my_vlm.encode(frames)      # your VLM here

asyncio.run(run())
```

### Synchronous usage

```python
from vision_preprocessor import VisionPreprocessor

with VisionPreprocessor("lecture.mp4", frame_interval_sec=5.0) as vp:
    for record in vp.iter_frames_sync():
        print(record.frame_index, record.timestamp_ms)
```

### Dry run (no video file needed)

```bash
python vision_preprocessor.py
```

A synthetic 10-second test video is generated in-memory and the full pipeline
is exercised, printing per-frame metadata to stdout.

---

## FrameRecord fields

```python
@dataclass
class FrameRecord:
    pixel_data:             np.ndarray   # (H, W, 3) uint8 BGR
    timestamp_ms:           float        # position in video [ms]
    frame_index:            int          # 0-based extraction index
    original_aspect_ratio:  float        # width / height before resize
    source_path:            str          # absolute path to source video
```

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                  VisionPreprocessor                   │
│                                                       │
│  ┌─────────────────────┐    bounded Queue (maxsize=64)│
│  │  _FrameProducer      │──────────────────────────►  │
│  │  (daemon thread)     │                             │
│  │  cv2.VideoCapture    │  ◄── stop_event (threading) │
│  └─────────────────────┘                             │
│                                                       │
│  Async consumer (main event loop)                     │
│    └─ iter_frames_async()                             │
│         └─ stream_batches()  ──► list[FrameRecord]    │
│                                                       │
│  Hardware dispatch                                    │
│    GPU available → _resize_gpu()  (cv2.cuda)          │
│    CPU fallback  → _resize_cpu()  (INTER_AREA + OMP)  │
└──────────────────────────────────────────────────────┘
```

---

## Environment variables

None required. All configuration is passed via constructor arguments.

---

## License

MIT
