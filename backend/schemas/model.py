from pydantic import BaseModel
from typing import Dict, Any

class ClassMetric(BaseModel):
    iou: float
    dice: float
    precision: float
    recall: float

class ModelInfoResponse(BaseModel):
    name: str
    classes: Dict[int, str]
    resolution: int
    best_epoch: int
    mIoU: float
    mean_dice: float
    pixel_accuracy: float
    class_wise: Dict[str, ClassMetric]
    backbone: str
    training_dataset_size: int
    validation_dataset_size: int
