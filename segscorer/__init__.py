"""segscorer -- a network to score the quality of segmentation masks."""

from .scorer import SegmentationScorer
from .losses import TripletScorerLoss
from .lightning_module import SegScorer
from .data import TripletDataset, SegScorerDataModule

__all__ = [
    "SegmentationScorer",
    "TripletScorerLoss",
    "SegScorer",
    "TripletDataset",
    "SegScorerDataModule",
]
