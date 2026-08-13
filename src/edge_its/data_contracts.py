from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Any

@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    mask: Optional[Any] = None

@dataclass
class TrackedObject:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    center: Tuple[float, float]
    anchor_point: Tuple[float, float]
    timestamp: float
    history: List[Tuple[float, float]] = field(default_factory=list)
    mask: Optional[Any] = None

@dataclass
class FrameResult:
    frame_id: int
    timestamp: float
    detections: List[Detection] = field(default_factory=list)
    tracks: List[TrackedObject] = field(default_factory=list)
    analytics_events: List[Any] = field(default_factory=list)
    performance_metrics: dict = field(default_factory=dict)