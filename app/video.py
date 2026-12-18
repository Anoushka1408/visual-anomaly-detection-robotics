"""Bounded sequential video decoding, independent of HTTP and model state."""

import math
import time

import cv2

MAX_SOURCE_PIXELS = 16_000_000


class VideoError(ValueError):
    pass


def analyse_video(path, analyse_frame, frame_step, max_frames):
    """Read in source order; source timestamps use container-reported constant FPS."""
    if frame_step < 1 or max_frames < 1:
        raise ValueError("frame_step and max_frames must be positive")
    capture = cv2.VideoCapture(str(path))
    frames, decoded, truncated = [], 0, False
    start = time.perf_counter()
    try:
        if not capture.isOpened():
            raise VideoError("Could not open that file as a video")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        fps = fps if math.isfinite(fps) and fps > 0 else None
        count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        count = int(count) if math.isfinite(count) and count > 0 else None
        while True:
            ok, image = capture.read()
            if not ok:
                break
            source_index = decoded
            decoded += 1
            if image is None or image.size == 0:
                raise VideoError("Video contains an unreadable frame")
            if image.shape[0] * image.shape[1] > MAX_SOURCE_PIXELS:
                raise VideoError("Video frame exceeds the 16 megapixel limit")
            if source_index % frame_step:
                continue
            if len(frames) == max_frames:
                truncated = True
                break
            result = analyse_frame(image)
            frames.append(
                {
                    **result,
                    "sample_index": len(frames),
                    "source_frame_index": source_index,
                    "timestamp_s": source_index / fps if fps else None,
                }
            )
        if not frames:
            raise VideoError("Video contains no decodable frames")
        return {
            "frames": frames,
            "sampled_frames": len(frames),
            "decoded_frames": decoded,
            "source_fps": fps,
            "source_frame_count": count,
            "frame_step": frame_step,
            "truncated": truncated,
            "end_reason": "frame_limit" if truncated else "decoder_end",
            "decode_incomplete": bool(not truncated and count and decoded < count),
            "timestamp_note": "Times use container-reported FPS; variable-frame-rate timing is approximate.",
            "processing_ms": round((time.perf_counter() - start) * 1000, 1),
        }
    finally:
        capture.release()
