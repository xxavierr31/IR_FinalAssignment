"""Pretrained CLIP image and text encoder (training-free)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from config import MODEL_CONFIG
from src.feedback import l2_normalize


def _extract_feature_tensor(output: Any) -> Any:
    """Handle tensor or ModelOutput returns across transformers versions."""
    import torch

    if isinstance(output, torch.Tensor):
        return output
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        val = getattr(output, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported CLIP feature output type: {type(output)!r}")


class CLIPEncoder:
    """Wrapper around HuggingFace Transformers CLIPModel and CLIPProcessor."""

    def __init__(
        self,
        model_id: str = MODEL_CONFIG.model_id,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.model_id = model_id
        self.backend = "transformers"

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        print(f"[encoder] Loading {self.model_id} on device={self.device} ...", flush=True)
        self.processor = CLIPProcessor.from_pretrained(self.model_id)
        self.model = CLIPModel.from_pretrained(self.model_id)
        self.model.to(self.device)
        self.model.eval()
        self.embedding_dim = int(self.model.config.projection_dim)
        print(
            f"[encoder] Loaded {self.model_id} (dim={self.embedding_dim}, device={self.device}).",
            flush=True,
        )

    def preprocessing_signature(self) -> dict[str, Any]:
        """Return deterministic model + preprocessing metadata for cache validation."""
        def _to_jsonable(val: Any) -> Any:
            if val is None or isinstance(val, (bool, int, float, str)):
                return val
            if hasattr(val, "to_dict") and callable(val.to_dict):
                return {
                    str(k): _to_jsonable(v)
                    for k, v in val.to_dict().items()
                    if v is not None
                }
            if hasattr(val, "items") and callable(val.items):
                return {
                    str(k): _to_jsonable(v)
                    for k, v in val.items()
                    if v is not None
                }
            if isinstance(val, (list, tuple)):
                return [_to_jsonable(v) for v in val]
            if hasattr(val, "__dict__"):
                return {
                    str(k): _to_jsonable(v)
                    for k, v in vars(val).items()
                    if not k.startswith("_") and v is not None
                }
            return str(val)

        ip = self.processor.image_processor
        tok = self.processor.tokenizer
        return {
            "backend": self.backend,
            "model_id": self.model_id,
            "embedding_dim": self.embedding_dim,
            "image_size": _to_jsonable(getattr(ip, "size", None)),
            "crop_size": _to_jsonable(getattr(ip, "crop_size", None)),
            "image_mean": [float(x) for x in getattr(ip, "image_mean", [])],
            "image_std": [float(x) for x in getattr(ip, "image_std", [])],
            "do_center_crop": bool(getattr(ip, "do_center_crop", True)),
            "do_normalize": bool(getattr(ip, "do_normalize", True)),
            "max_text_length": int(getattr(tok, "model_max_length", 77)),
        }

    def encode_text(self, text: str, normalize: bool = True) -> np.ndarray:
        """Encode a text query into a float32 vector (D,).

        When normalize=True (default), returns an L2-normalized unit vector.
        When normalize=False, returns the raw projected feature vector so
        MMRet-large's learned modality norms are preserved for composed fusion.
        """
        import torch

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text query must be a non-empty string.")

        inputs = self.processor(
            text=[text.strip()],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            feats = _extract_feature_tensor(self.model.get_text_features(**inputs))
            vec = feats[0].detach().float().cpu().numpy()

        normed = l2_normalize(vec)
        if normed is None:
            raise RuntimeError("Encoded text vector has degenerate norm.")
        if normalize:
            return normed
        return np.ascontiguousarray(vec, dtype=np.float32)

    def encode_image(self, image: Image.Image | str | Path, normalize: bool = True) -> np.ndarray:
        """Encode a single PIL image or file path into a float32 vector (D,).

        When normalize=True (default), returns an L2-normalized unit vector.
        When normalize=False, returns the raw projected feature vector for
        MMRet-large native composed fusion.
        """
        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                pil_img = img.convert("RGB")
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        else:
            raise TypeError(f"Expected PIL.Image.Image or path, got {type(image)!r}")

        batch = self._encode_pil_batch([pil_img], normalize=normalize)
        return batch[0]

    def _encode_pil_batch(self, images: Sequence[Image.Image], normalize: bool = True) -> np.ndarray:
        import torch

        inputs = self.processor(images=list(images), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            if self.device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = _extract_feature_tensor(self.model.get_image_features(**inputs))
            else:
                feats = _extract_feature_tensor(self.model.get_image_features(**inputs))
            arr = feats.detach().float().cpu().numpy()

        norms = np.linalg.norm(arr.astype(np.float64), axis=1, keepdims=True)
        if np.any(norms <= 1e-12) or not np.all(np.isfinite(arr)):
            raise RuntimeError("Encountered degenerate or non-finite image embedding.")
        if normalize:
            return np.ascontiguousarray((arr / norms).astype(np.float32))
        return np.ascontiguousarray(arr, dtype=np.float32)

    def encode_images_batch(
        self,
        image_paths: Sequence[Path | str],
        batch_size: int = MODEL_CONFIG.batch_size,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Batch-encode gallery images into a contiguous L2-normalized float32 array (N, D)."""
        total = len(image_paths)
        if total == 0:
            raise ValueError("Cannot encode an empty list of image paths.")

        out = np.empty((total, self.embedding_dim), dtype=np.float32)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            pil_batch: list[Image.Image] = []
            for p in image_paths[start:end]:
                with Image.open(p) as img:
                    pil_batch.append(img.convert("RGB"))
            out[start:end] = self._encode_pil_batch(pil_batch)
            if progress_cb is not None:
                progress_cb(end, total)
            elif end == total or (start // batch_size) % 10 == 0:
                print(f"[encoder] Encoded {end}/{total} images", flush=True)

        return np.ascontiguousarray(out, dtype=np.float32)
