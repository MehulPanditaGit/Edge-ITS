from typing import List, Tuple, Dict, Any
import logging
from edge_its.data_contracts import TrackedObject
from edge_its.analytics.events import LineCrossEvent, IntrusionEvent
from edge_its.analytics.geometry import intersect, calculate_direction, is_inside_polygon

class TrafficAnalyticsEngine:
    def __init__(self, line_coords: Tuple[Tuple[int, int], Tuple[int, int]] = None, 
                 roi_polygon: List[Tuple[int, int]] = None):
        self.line = line_coords
        self.roi = roi_polygon
        
        # State to prevent duplicate events
        self.crossed_ids = set()
        self.intruding_ids = set()
        
        # Counters
        self.counts = {
            "total_crossed": 0,
            "dir_in": 0,
            "dir_out": 0,
            "classes": {}
        }
        self.events_log = []

    def process(self, tracks: List[TrackedObject]) -> List[Any]:
        current_events = []
        
        for track in tracks:
            # 1. Line Crossing Logic
            if self.line and track.track_id not in self.crossed_ids and len(track.history) >= 2:
                # Check line intersection against the trajectory (last 2 points)
                p1 = track.history[-2]
                p2 = track.history[-1]
                L1, L2 = self.line
                
                if intersect(L1, L2, p1, p2):
                    self.crossed_ids.add(track.track_id)
                    
                    # Calculate direction relative to line vector L1 -> L2
                    side = calculate_direction(L1, L2, p2)
                    direction = "IN" if side > 0 else "OUT"
                    
                    event = LineCrossEvent(
                        track_id=track.track_id, 
                        class_name=track.class_name, 
                        timestamp=track.timestamp,
                        direction=direction
                    )
                    current_events.append(event)
                    self.events_log.append(event)
                    
                    # Update counts
                    self.counts["total_crossed"] += 1
                    if direction == "IN": 
                        self.counts["dir_in"] += 1
                    else: 
                        self.counts["dir_out"] += 1
                    
                    self.counts["classes"][track.class_name] = self.counts["classes"].get(track.class_name, 0) + 1
                    logging.info(f"[COUNT UPDATED] Track #{track.track_id} ({track.class_name}) crossed line {direction}. Total IN: {self.counts['dir_in']} | OUT: {self.counts['dir_out']}")

            # 2. ROI Intrusion Logic
            if self.roi:
                is_inside = is_inside_polygon(track.anchor_point, self.roi)
                if is_inside and track.track_id not in self.intruding_ids:
                    self.intruding_ids.add(track.track_id)
                    event = IntrusionEvent(
                        track_id=track.track_id,
                        class_name=track.class_name,
                        timestamp=track.timestamp,
                        zone_name="Restricted_ROI"
                    )
                    current_events.append(event)
                    self.events_log.append(event)
                    logging.info(f"[ROI INTRUSION] Track #{track.track_id} ({track.class_name}) entered restricted zone.")
                elif not is_inside and track.track_id in self.intruding_ids:
                    self.intruding_ids.remove(track.track_id)

        return current_events