"""
Muse Color Match (Batched)
===========================
Drop-in replacement for KJNodes' ColorMatchV2 for long video sequences.

The original node processes every frame (via a thread pool), keeps every
processed frame alive in a Python list, then calls torch.stack() on the
entire list to build the output -- and color_matcher's own Normalizer
unconditionally upcasts every frame to float64 internally regardless of
input dtype (color_matcher/normalizer.py: np.asarray(data, dtype='float64')),
so that final stack briefly holds the *entire* video at float64 before the
node downcasts back to float32. For a few thousand 1080p+ frames that peak
is tens of GB beyond what the final video tensor alone needs, and is what
crashes long runs.

This node keeps only a handful of frames' worth of temporaries alive at any
moment by processing in small batches, downcasting away from float64
immediately per-frame (not at the end), and writing each result directly
into a single preallocated output tensor instead of ever building a second
full-length list/stack.

Caveat this does NOT solve: the final IMAGE tensor this node returns still
has to be one contiguous batch of every frame, at whatever output_precision
you choose (~51GB at float32 or ~25.5GB at float16 for 2040 frames at
1088x1920). Batching removes the large *temporary* overhead on top of that,
it doesn't make an arbitrarily long video free.
"""

import gc
import logging

import numpy as np
import torch

log = logging.getLogger("MuseColorMatch")

try:
    from color_matcher import ColorMatcher
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - surfaced to the user, not swallowed
    ColorMatcher = None
    _IMPORT_ERROR = exc

try:
    from comfy.utils import ProgressBar
except Exception:  # pragma: no cover - only used for UI progress, never required
    ProgressBar = None

# Real methods color_matcher supports (color_matcher/top_level.py METHODS),
# minus 'default' (redundant alias for 'mvgd') and minus kjnodes' separate
# GPU/Kornia-only 'reinhard_lab_gpu' path, which isn't part of this library
# and doesn't fit this node's CPU-batched design.
METHODS = ["mkl", "hm", "reinhard", "mvgd", "hm-mvgd-hm", "hm-mkl-hm"]


def _resolve_target_dtype(output_precision: str, images_dtype: torch.dtype) -> torch.dtype:
    if output_precision == "float16":
        return torch.float16
    if output_precision == "float32":
        return torch.float32
    # match_input -- only preserve sensible floating image dtypes, anything
    # else (e.g. an accidental int/uint8 IMAGE) falls back to float32.
    if images_dtype in (torch.float16, torch.bfloat16, torch.float32):
        return images_dtype
    return torch.float32


class MuseColorMatchBatched:
    CATEGORY = "Muse Collective/Image"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "match"
    DESCRIPTION = (
        "Batched, memory-bounded replacement for ColorMatchV2 -- processes a "
        "video a few frames at a time instead of holding the whole sequence "
        "(and color_matcher's internal float64 copies of it) in RAM at once. "
        "Same color_matcher library and methods under the hood, drop-in "
        "compatible with ColorMatchV2's method/strength/multithread behavior."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "reference": ("IMAGE",),
                "method": (METHODS, {"default": "mkl"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "batch_size": ("INT", {"default": 4, "min": 1, "max": 64, "step": 1}),
                "workers": ("INT", {"default": 1, "min": 1, "max": 16, "step": 1}),
                "output_precision": (["match_input", "float16", "float32"], {"default": "float16"}),
                "cleanup_between_batches": ("BOOLEAN", {"default": True}),
            },
        }

    def match(self, images, reference, method, strength, batch_size, workers,
              output_precision, cleanup_between_batches):
        if ColorMatcher is None:
            raise ImportError(
                "color_matcher is not installed. Add 'color-matcher' to "
                "requirements.txt / pip install it into ComfyUI's embedded "
                "python. Original import error: %r" % (_IMPORT_ERROR,)
            )

        if images.ndim != 4 or images.shape[-1] not in (3, 4):
            raise ValueError(
                f"Expected IMAGE tensor shaped [batch, H, W, 3-or-4], got {tuple(images.shape)}"
            )
        total_frames = images.shape[0]
        if total_frames == 0:
            raise ValueError("images batch is empty (0 frames).")
        if reference.ndim != 4 or reference.shape[0] == 0:
            raise ValueError(f"Invalid reference image batch shape: {tuple(reference.shape)}")

        target_dtype = _resolve_target_dtype(output_precision, images.dtype)
        ref_batch_size = reference.shape[0]

        log.info(
            "[Muse Color Match] Processing %d frames, batch_size=%d, workers=%d, "
            "method=%s, output=%s", total_frames, batch_size, workers,
            method, output_precision,
        )

        # Preallocate the full output once -- this is the one unavoidable
        # full-length allocation (the final IMAGE this node has to return),
        # everything else in this function stays bounded to a few frames.
        output = torch.empty(
            (total_frames, images.shape[1], images.shape[2], 3),
            dtype=target_dtype, device="cpu",
        )

        # Reference frames only need converting once each, not once per
        # source frame -- cache whichever distinct reference frames actually
        # get used (usually just 1, when a single still photo is the ref).
        ref_np_cache = {}

        def get_ref_np(ref_idx: int) -> np.ndarray:
            cached = ref_np_cache.get(ref_idx)
            if cached is None:
                cached = (
                    reference[ref_idx, :, :, :3]
                    .detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
                )
                ref_np_cache[ref_idx] = cached
            return cached

        def process_frame(index: int):
            ref_idx = min(index, ref_batch_size - 1)
            src_np = (
                images[index, :, :, :3]
                .detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            )
            ref_np = get_ref_np(ref_idx)

            cm = ColorMatcher()
            try:
                matched_np = cm.transfer(src=src_np, ref=ref_np, method=method)
            except Exception as exc:
                log.warning("[Muse Color Match] Frame %d color match failed, passing through: %s", index, exc)
                matched_np = src_np

            if matched_np.shape != src_np.shape:
                raise RuntimeError(
                    f"Color matcher returned shape {matched_np.shape}, expected {src_np.shape} (frame {index})"
                )

            # Force away from color_matcher's internal float64 immediately --
            # this, done per-frame instead of once at the very end on the
            # whole video, is the actual fix for the crash.
            matched_np = np.ascontiguousarray(matched_np, dtype=np.float32)
            if not np.isfinite(matched_np).all():
                matched_np = np.nan_to_num(matched_np, nan=0.0, posinf=1.0, neginf=0.0)

            if strength != 1.0:
                matched_np = src_np + strength * (matched_np - src_np)
            np.clip(matched_np, 0.0, 1.0, out=matched_np)

            result = torch.from_numpy(matched_np)
            if result.dtype != target_dtype:
                result = result.to(dtype=target_dtype)
            return index, result

        progress = ProgressBar(total_frames) if ProgressBar is not None else None

        if workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            # Pool created once, but only ever fed one batch's worth of
            # indices at a time -- never more outstanding work than
            # batch_size, regardless of how long the video is.
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for start in range(0, total_frames, batch_size):
                    end = min(start + batch_size, total_frames)
                    batch_results = list(executor.map(process_frame, range(start, end)))
                    for index, result in batch_results:
                        output[index].copy_(result)
                    del batch_results
                    if cleanup_between_batches:
                        gc.collect()
                    if progress is not None:
                        progress.update(end - start)
        else:
            for start in range(0, total_frames, batch_size):
                end = min(start + batch_size, total_frames)
                for index in range(start, end):
                    _, result = process_frame(index)
                    output[index].copy_(result)
                    del result
                if cleanup_between_batches:
                    gc.collect()
                if progress is not None:
                    progress.update(end - start)

        log.info("[Muse Color Match] Completed %d frames", total_frames)
        return (output,)
