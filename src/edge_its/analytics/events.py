from dataclasses import dataclass

@dataclass
class AnalyticsEvent:
    track_id: int
    class_name: str
    timestamp: float

@dataclass
class LineCrossEvent(AnalyticsEvent):
    direction: str  # e.g., "A_to_B" or "B_to_A"

@dataclass
class IntrusionEvent(AnalyticsEvent):
    zone_name: str
