import numpy as np
from typing import List, Dict, Tuple
import time
import supervision as sv

from edge_its.data_contracts import Detection, TrackedObject

class ByteTrackAdapter:
    def __init__(self, track_thresh: float = 0.25, track_buffer: int = 30, match_thresh: float = 0.8, max_history: int = 30):
        # Initialize the supervision ByteTrack implementation using the updated API parameters
        self.tracker = sv.ByteTrack(
            track_activation_threshold=track_thresh,
            lost_track_buffer=track_buffer,
            minimum_matching_threshold=match_thresh
        )
        self.max_history = max_history
        self.history: Dict[int, List[Tuple[float, float]]] = {}

    def update(self, detections: List[Detection]) -> List[TrackedObject]:
        """
        Takes a list of normalized Detections, updates the tracker, 
        and returns a list of TrackedObjects with persistent IDs and history.
        """
        if not detections:
            # Step the tracker with empty detections to age out lost tracks
            empty_sv_detections = sv.Detections.empty()
            # Suppress warning for empty update by returning early if no previous tracks exist
            if len(self.history) == 0:
                return []
            self.tracker.update_with_detections(empty_sv_detections)
            return []

        # Convert Edge-ITS Detections to supervision Detections
        xyxy = np.array([d.bbox_xyxy for d in detections])
        confidence = np.array([d.confidence for d in detections])
        class_id = np.array([d.class_id for d in detections])
        
        sv_detections = sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id
        )

        # Update tracker
        tracked_sv_detections = self.tracker.update_with_detections(sv_detections)

        tracked_objects = []
        current_time = time.time()

        # Supervision ByteTrack returns detections with populated tracker_id
        for i in range(len(tracked_sv_detections)):
            t_xyxy = tracked_sv_detections.xyxy[i]
            t_conf = tracked_sv_detections.confidence[i]
            t_cls_id = tracked_sv_detections.class_id[i]
            track_id = tracked_sv_detections.tracker_id[i]
            
            # Recover class name AND mask from original detections
            t_cls_name = f"class_{t_cls_id}"
            t_mask = None
            
            for original_det in detections:
                o_x1, o_y1, o_x2, o_y2 = original_det.bbox_xyxy
                t_x1, t_y1, t_x2, t_y2 = t_xyxy
                
                # If bounding boxes are virtually identical, it's the same detection
                if abs(o_x1 - t_x1) < 1.0 and abs(o_y1 - t_y1) < 1.0:
                    t_cls_name = original_det.class_name
                    t_mask = original_det.mask
                    break

            # Calculate centers
            x1, y1, x2, y2 = t_xyxy
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            anchor_point = ((x1 + x2) / 2.0, y2)

            # Update History
            if track_id not in self.history:
                self.history[track_id] = []
            self.history[track_id].append(anchor_point)
            
            if len(self.history[track_id]) > self.max_history:
                self.history[track_id] = self.history[track_id][-self.max_history:]

            tracked_objects.append(TrackedObject(
                track_id=track_id,
                class_id=t_cls_id,
                class_name=t_cls_name,
                confidence=t_conf,
                bbox_xyxy=tuple(t_xyxy),
                center=center,
                anchor_point=anchor_point,
                timestamp=current_time,
                history=list(self.history[track_id]),
                mask=t_mask  # Pass the extracted mask!
            ))

        return tracked_objects