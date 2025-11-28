from abc import ABC, abstractmethod
from typing import Generic, TypeVar, Dict, Any, Optional

from torch import nn

from ...dataset.types import BatchedViews, DataShim
from ..types import Gaussians

T = TypeVar("T")


class Encoder(nn.Module, ABC, Generic[T]):
    cfg: T

    def __init__(self, cfg: T) -> None:
        super().__init__()
        self.cfg = cfg

    @abstractmethod
    def forward(
        self,
        context: BatchedViews,
        deterministic: bool,
    ) -> Gaussians:
        """
        Standard encoder forward: must be implemented by subclasses.
        Should return only Gaussians.
        """
        raise NotImplementedError

    def get_data_shim(self) -> DataShim:
        """The default shim doesn't modify the batch."""
        return lambda x: x

    # 🔹 NEW: generic feature-returning API
    def forward_with_features(
        self,
        context: BatchedViews,
        deterministic: bool,
        global_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Default implementation: just call `forward` and return gaussians.
        Encoders that use ViT / DINO and want to expose intermediate
        features (for SDF, monocular priors, etc.) should override this.
        """
        gaussians = self.forward(context=context, deterministic=deterministic)
        return {
            "gaussians": gaussians,
            "image_features": None,   # to be filled by concrete encoders
            "vit_features": None,     # to be filled by concrete encoders
        }
