from pydantic import BaseModel
from typing import Dict, Any, List

class ClassCoverage(BaseModel):
    pixels: int
    percentage: float

class RegionsCount(BaseModel):
    buildings: int
    roads: int
    water_bodies: int

class GeospatialInfo(BaseModel):
    available: bool
    message: str

class FilePaths(BaseModel):
    original: str
    mask: str
    colored: str
    overlay: str
    conf: str

class PredictionResponse(BaseModel):
    id: str
    filename: str
    original_resolution: str
    inference_resolution: str
    inference_time_ms: float
    coverage: Dict[str, ClassCoverage]
    regions: RegionsCount
    geospatial: GeospatialInfo
    paths: FilePaths
    timestamp: str
    overall_confidence: float
    per_class_confidence: Dict[str, Any]
    polygons: Dict[str, List[Any]]

