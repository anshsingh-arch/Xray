"""TorchXRayVision DenseNet121 preprocessing and inference engine."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms as transforms
import torchxrayvision as xrv

from backend.app.core.config import get_settings


class ChestXRayModelService:
    """Thread-safe lazy loader and inference runner for TorchXRayVision DenseNet121."""

    def __init__(
        self,
        weights_name: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        device_preference: str = "auto",
    ) -> None:
        settings = get_settings()
        self.weights_name = weights_name or settings.xray_model_weights
        self.cache_dir = Path(cache_dir or settings.model_cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = self._resolve_device(device_preference or settings.xray_device)
        self._model: Optional[xrv.models.DenseNet] = None
        self._lock = threading.Lock()
        self._preprocess = transforms.Compose(
            [
                xrv.datasets.XRayCenterCrop(),
                xrv.datasets.XRayResizer(224),
            ]
        )

    @staticmethod
    def _resolve_device(preference: str) -> torch.device:
        if preference == "cpu":
            return torch.device("cpu")
        if preference == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_model(self) -> xrv.models.DenseNet:
        """Load and cache the pretrained DenseNet121 model."""
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                model = xrv.models.DenseNet(
                    weights=self.weights_name,
                    cache_dir=str(self.cache_dir),
                )
                model.eval()
                model.to(self.device)
                self._model = model
        return self._model

    @property
    def pathologies(self) -> List[str]:
        """Return exact pathology labels trained by the loaded checkpoint."""
        model = self.get_model()
        return list(model.pathologies)

    def preprocess(self, gray_0_255: np.ndarray) -> torch.Tensor:
        """Apply TorchXRayVision documented normalization, center crop, and 224x224 resize."""
        clipped = np.clip(gray_0_255.astype(np.float32), 0.0, 255.0)
        normalized = xrv.datasets.normalize(clipped, maxval=255.0, reshape=True)
        transformed = self._preprocess(normalized)
        tensor = torch.from_numpy(transformed).unsqueeze(0).to(dtype=torch.float32, device=self.device)
        return tensor

    def predict(self, gray_0_255: np.ndarray) -> Tuple[Dict[str, float], List[str]]:
        """Run forward pass under torch.no_grad() and return label->score mapping."""
        model = self.get_model()
        tensor = self.preprocess(gray_0_255)
        with torch.no_grad():
            outputs = model(tensor)
        scores_np = outputs.detach().cpu().numpy().reshape(-1)
        labels = list(model.pathologies)
        if len(scores_np) != len(labels):
            raise RuntimeError(
                f"Model output count ({len(scores_np)}) does not match model.pathologies ({len(labels)})."
            )
        results: Dict[str, float] = {}
        for label, raw_val in zip(labels, scores_np):
            val = float(np.clip(raw_val, 0.0, 1.0))
            results[label] = round(val, 6)
        return results, labels


_default_service: Optional[ChestXRayModelService] = None
_service_lock = threading.Lock()


def get_xray_model_service() -> ChestXRayModelService:
    """Return singleton ChestXRayModelService instance."""
    global _default_service
    if _default_service is None:
        with _service_lock:
            if _default_service is None:
                _default_service = ChestXRayModelService()
    return _default_service
