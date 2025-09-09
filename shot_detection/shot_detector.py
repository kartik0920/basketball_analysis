import numpy as np
import math
import sys

sys.path.append("../")
from utils.bbox_utils import get_center_of_bbox, measure_distance


class ShotDetector:
    """
    Enhanced shot detector that handles both regular shots and dunks.
    """

    def __init__(
        self,
        hoop_keypoint_idx=None,
        # Regular shot thresholds
        primary_overlap_threshold=0.05,
        secondary_overlap_threshold=0.01,
        proximity_threshold=100,
        # Dunk-specific thresholds
        dunk_overlap_threshold=0.3,  # Higher overlap for dunks
        dunk_velocity_threshold=15,  # Fast downward movement
        dunk_proximity_threshold=80,  # Closer to hoop
        trajectory_frames=5,
        shot_cooldown=20,
    ):
        """
        Initialize with parameters for both regular shots and dunks.
        """
        self.hoop_keypoint_idx = hoop_keypoint_idx

        # Regular shot parameters
        self.primary_overlap_threshold = primary_overlap_threshold
        self.secondary_overlap_threshold = secondary_overlap_threshold
        self.proximity_threshold = proximity_threshold

        # Dunk-specific parameters
        self.dunk_overlap_threshold = dunk_overlap_threshold
        self.dunk_velocity_threshold = dunk_velocity_threshold
        self.dunk_proximity_threshold = dunk_proximity_threshold

        self.trajectory_frames = trajectory_frames
        self.shot_cooldown = shot_cooldown

        # Multiple hoop region sizes
        self.large_hoop_size = (200, 120)  # Even larger for dunks
        self.medium_hoop_size = (150, 100)
        self.small_hoop_size = (100, 80)

        # Ball tracking
        self.ball_positions_history = []
        self.max_history = 25  # Longer history for better dunk detection

        # Shot statistics
        self.team_shots = {1: 0, 2: 0}
        self.player_shots = {}
        self.shot_events = []
        self.last_shot_frame = -100

        # Debug tracking
        self.debug_info = []
        self.dunk_attempts = []

    def get_multiple_hoop_regions(self, court_keypoints, frame_shape):
        """
        Generate multiple hoop regions optimized for both shots and dunks.
        """
        hoop_regions = []
        frame_height, frame_width = frame_shape[:2]

        # Strategy 1: Use keypoint if available
        if (
            court_keypoints
            and self.hoop_keypoint_idx is not None
            and self.hoop_keypoint_idx < len(court_keypoints)
        ):
            try:
                hoop_x, hoop_y = court_keypoints[self.hoop_keypoint_idx]

                # Create multiple sized regions around the keypoint
                for size_name, (w, h) in [
                    ("large", self.large_hoop_size),
                    ("medium", self.medium_hoop_size),
                    ("small", self.small_hoop_size),
                ]:
                    x1 = int(hoop_x - w // 2)
                    y1 = int(hoop_y - h // 2)
                    x2 = int(hoop_x + w // 2)
                    y2 = int(hoop_y + h // 2)
                    hoop_regions.append(
                        {
                            "bbox": (x1, y1, x2, y2),
                            "type": f"keypoint_{size_name}",
                            "center": (hoop_x, hoop_y),
                        }
                    )
            except (IndexError, TypeError):
                pass

        # Strategy 2: Multiple estimated positions with extended vertical range for dunks
        estimated_positions = [
            (0.85, 0.12, 0.28),  # Top right - extended down for dunks
            (0.15, 0.12, 0.28),  # Top left - extended down for dunks
            (0.85, 0.20, 0.35),  # Right side, lower
            (0.15, 0.20, 0.35),  # Left side, lower
        ]

        for i, (x_ratio, y_ratio_top, y_ratio_bottom) in enumerate(estimated_positions):
            hoop_x = int(frame_width * x_ratio)
            hoop_y_center = int(frame_height * ((y_ratio_top + y_ratio_bottom) / 2))

            # Extended height region for dunks
            w, h = self.large_hoop_size
            h = int(h * 1.5)  # 50% taller for dunk detection

            x1 = hoop_x - w // 2
            y1 = hoop_y_center - h // 2
            x2 = hoop_x + w // 2
            y2 = hoop_y_center + h // 2

            hoop_regions.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "type": f"estimated_extended_{i}",
                    "center": (hoop_x, hoop_y_center),
                }
            )

        return hoop_regions

    def calculate_overlap_and_proximity(self, ball_bbox, hoop_region):
        """
        Calculate overlap and proximity with enhanced precision.
        """
        if not ball_bbox or not hoop_region:
            return 0.0, float("inf")

        ball_center = get_center_of_bbox(ball_bbox)
        hoop_bbox = hoop_region["bbox"]
        hoop_center = hoop_region["center"]

        # Calculate overlap
        bx1, by1, bx2, by2 = ball_bbox
        hx1, hy1, hx2, hy2 = hoop_bbox

        inter_x1 = max(bx1, hx1)
        inter_y1 = max(by1, hy1)
        inter_x2 = min(bx2, hx2)
        inter_y2 = min(by2, hy2)

        overlap = 0.0
        if inter_x2 > inter_x1 and inter_y2 > inter_y1:
            intersection_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
            ball_area = (bx2 - bx1) * (by2 - by1)
            if ball_area > 0:
                overlap = intersection_area / ball_area

        # Calculate proximity
        proximity = measure_distance(ball_center, hoop_center)

        return overlap, proximity

    def analyze_dunk_pattern(self, recent_positions, hoop_center):
        """
        Analyze ball movement pattern for dunk characteristics.
        """
        if len(recent_positions) < 4:
            return {"is_dunk": False, "confidence": 0, "pattern": "insufficient_data"}

        # Calculate velocities between positions
        velocities = []
        vertical_velocities = []

        for i in range(1, len(recent_positions)):
            dx = recent_positions[i][0] - recent_positions[i - 1][0]
            dy = recent_positions[i][1] - recent_positions[i - 1][1]

            velocity = math.sqrt(dx * dx + dy * dy)
            velocities.append(velocity)
            vertical_velocities.append(dy)  # Positive = downward

        if not velocities:
            return {"is_dunk": False, "confidence": 0, "pattern": "no_velocity"}

        # Dunk characteristics
        avg_velocity = sum(velocities) / len(velocities)
        max_velocity = max(velocities)
        avg_vertical_velocity = sum(vertical_velocities) / len(vertical_velocities)
        max_downward_velocity = max(vertical_velocities)

        # Check for dunk patterns
        dunk_indicators = 0
        pattern_type = "regular_shot"

        # 1. High overall velocity (fast movement)
        if max_velocity > self.dunk_velocity_threshold:
            dunk_indicators += 2

        # 2. Strong downward movement
        if avg_vertical_velocity > 8:  # Significant downward movement
            dunk_indicators += 2

        # 3. Very fast downward movement in recent frames
        if max_downward_velocity > 12:
            dunk_indicators += 3
            pattern_type = "fast_dunk"

        # 4. Acceleration pattern (getting faster)
        if len(velocities) >= 3:
            recent_avg = sum(velocities[-3:]) / 3
            early_avg = sum(velocities[:3]) / 3
            if recent_avg > early_avg * 1.3:  # 30% faster recently
                dunk_indicators += 2

        # 5. Proximity to hoop during fast movement
        ball_center = recent_positions[-1]
        distance_to_hoop = measure_distance(ball_center, hoop_center)

        if distance_to_hoop < self.dunk_proximity_threshold and max_velocity > 10:
            dunk_indicators += 2

        # 6. Vertical trajectory (ball moving mostly up-down near hoop)
        if len(recent_positions) >= 4:
            total_horizontal = abs(recent_positions[-1][0] - recent_positions[0][0])
            total_vertical = abs(recent_positions[-1][1] - recent_positions[0][1])

            if total_vertical > total_horizontal * 1.5:  # More vertical than horizontal
                dunk_indicators += 1

        # Determine if it's likely a dunk
        is_dunk = dunk_indicators >= 4
        confidence = min(dunk_indicators / 8.0, 1.0)  # Scale to 0-1

        return {
            "is_dunk": is_dunk,
            "confidence": confidence,
            "pattern": pattern_type,
            "avg_velocity": avg_velocity,
            "max_velocity": max_velocity,
            "avg_vertical_velocity": avg_vertical_velocity,
            "max_downward_velocity": max_downward_velocity,
            "indicators": dunk_indicators,
        }

    def analyze_regular_shot_trajectory(self, recent_positions):
        """
        Analyze trajectory for regular shot patterns.
        """
        if len(recent_positions) < 3:
            return {"valid": False, "score": 0}

        trajectory_info = {
            "valid": False,
            "score": 0,
            "downward_movement": 0,
            "velocity_change": 0,
            "arc_quality": 0,
        }

        # Check for parabolic arc (typical of shots)
        y_positions = [pos[1] for pos in recent_positions]

        # Look for arc pattern (up then down, or just down)
        total_vertical = y_positions[-1] - y_positions[0]
        trajectory_info["downward_movement"] = total_vertical

        # Calculate velocity changes (deceleration indicates shot arc)
        if len(recent_positions) >= 4:
            velocities = []
            for i in range(1, len(recent_positions)):
                dx = recent_positions[i][0] - recent_positions[i - 1][0]
                dy = recent_positions[i][1] - recent_positions[i - 1][1]
                velocity = math.sqrt(dx * dx + dy * dy)
                velocities.append(velocity)

            if len(velocities) >= 2:
                velocity_change = velocities[-1] - velocities[0]
                trajectory_info["velocity_change"] = velocity_change

        # Scoring for regular shots
        score = 0

        # Moderate downward movement
        if 5 < total_vertical < 40:
            score += 3

        # Deceleration (ball slowing down)
        if trajectory_info["velocity_change"] < -2:
            score += 2

        # Not too fast (unlike dunks)
        avg_velocity = sum(
            [
                math.sqrt(
                    (recent_positions[i][0] - recent_positions[i - 1][0]) ** 2
                    + (recent_positions[i][1] - recent_positions[i - 1][1]) ** 2
                )
                for i in range(1, len(recent_positions))
            ]
        ) / (len(recent_positions) - 1)

        if avg_velocity < 10:  # Regular shot speed
            score += 2

        trajectory_info["score"] = score
        trajectory_info["valid"] = score >= 4

        return trajectory_info

    def detect_shot_aggressive(self, ball_bbox, hoop_regions, frame_idx):
        """
        Enhanced detection for both regular shots and dunks.
        """
        if not ball_bbox or not hoop_regions:
            return False, {}

        # Update ball position history
        ball_center = get_center_of_bbox(ball_bbox)
        self.ball_positions_history.append(ball_center)

        if len(self.ball_positions_history) > self.max_history:
            self.ball_positions_history.pop(0)

        # Check cooldown
        if frame_idx - self.last_shot_frame < self.shot_cooldown:
            return False, {}

        # Test all hoop regions
        best_detection = {
            "shot_detected": False,
            "best_overlap": 0,
            "best_proximity": float("inf"),
            "region_type": None,
            "detection_reason": None,
            "shot_type": "unknown",
        }

        for region in hoop_regions:
            overlap, proximity = self.calculate_overlap_and_proximity(ball_bbox, region)

            shot_detected = False
            detection_reason = None
            shot_type = "regular"

            # DUNK DETECTION (priority)
            if len(self.ball_positions_history) >= 4:
                dunk_analysis = self.analyze_dunk_pattern(
                    self.ball_positions_history[-6:], region["center"]
                )

                if dunk_analysis["is_dunk"] and dunk_analysis["confidence"] > 0.5:
                    # Dunk detection criteria
                    if overlap > self.dunk_overlap_threshold or (
                        proximity < self.dunk_proximity_threshold and overlap > 0.1
                    ):
                        shot_detected = True
                        shot_type = "dunk"
                        detection_reason = f"dunk_pattern_conf_{dunk_analysis['confidence']:.2f}_vel_{dunk_analysis['max_velocity']:.1f}"

                        # Store dunk attempt info
                        self.dunk_attempts.append(
                            {
                                "frame": frame_idx,
                                "analysis": dunk_analysis,
                                "overlap": overlap,
                                "proximity": proximity,
                            }
                        )

            # REGULAR SHOT DETECTION (if not dunk)
            if not shot_detected:
                # Method 1: High overlap
                if overlap > self.primary_overlap_threshold:
                    shot_detected = True
                    detection_reason = f"high_overlap_{overlap:.3f}"

                # Method 2: Medium overlap + proximity
                elif (
                    overlap > self.secondary_overlap_threshold
                    and proximity < self.proximity_threshold
                ):
                    shot_detected = True
                    detection_reason = (
                        f"overlap+proximity_{overlap:.3f}_{proximity:.1f}"
                    )

                # Method 3: Very close proximity
                elif proximity < 50:
                    shot_detected = True
                    detection_reason = f"close_proximity_{proximity:.1f}"

                # Method 4: Trajectory-based for regular shots
                elif len(self.ball_positions_history) >= self.trajectory_frames:
                    trajectory = self.analyze_regular_shot_trajectory(
                        self.ball_positions_history[-self.trajectory_frames :]
                    )
                    if trajectory["valid"] and (
                        overlap > 0.001 or proximity < self.proximity_threshold * 1.2
                    ):
                        shot_detected = True
                        detection_reason = f"trajectory_score_{trajectory['score']}"

            # Update best detection
            if shot_detected and (
                overlap > best_detection["best_overlap"]
                or proximity < best_detection["best_proximity"]
            ):
                best_detection.update(
                    {
                        "shot_detected": True,
                        "best_overlap": overlap,
                        "best_proximity": proximity,
                        "region_type": region["type"],
                        "detection_reason": detection_reason,
                        "shot_type": shot_type,
                    }
                )

        # Store debug info
        debug_entry = {
            "frame": frame_idx,
            "ball_center": ball_center,
            "best_overlap": best_detection["best_overlap"],
            "best_proximity": best_detection["best_proximity"],
            "shot_detected": best_detection["shot_detected"],
            "detection_reason": best_detection["detection_reason"],
            "region_type": best_detection["region_type"],
            "shot_type": best_detection.get("shot_type", "regular"),
            "trajectory_length": len(self.ball_positions_history),
        }
        self.debug_info.append(debug_entry)

        if best_detection["shot_detected"]:
            self.last_shot_frame = frame_idx
            print(
                f"{best_detection['shot_type'].upper()} DETECTED at frame {frame_idx}: {best_detection['detection_reason']} using {best_detection['region_type']}"
            )

        return best_detection["shot_detected"], best_detection

    def update_shot_statistics(self, player_id, team_id, frame_idx, detection_info):
        """
        Update shot statistics with shot type information.
        """
        if team_id not in [1, 2]:
            return False

        # Update team shots
        self.team_shots[team_id] += 1

        # Update player shots
        effective_player_id = (
            player_id if player_id != -1 else f"team_{team_id}_unknown"
        )

        if effective_player_id not in self.player_shots:
            self.player_shots[effective_player_id] = 0
        self.player_shots[effective_player_id] += 1

        # Record detailed shot event with type
        shot_event = {
            "frame": frame_idx,
            "player_id": effective_player_id,
            "team_id": team_id,
            "shot_type": detection_info.get("shot_type", "regular"),
            "detection_method": detection_info.get("detection_reason", "unknown"),
            "region_type": detection_info.get("region_type", "unknown"),
            "overlap": detection_info.get("best_overlap", 0),
            "proximity": detection_info.get("best_proximity", 0),
        }
        self.shot_events.append(shot_event)

        return True

    def detect_shots_in_video(
        self,
        ball_tracks,
        court_keypoints_per_frame,
        ball_possession,
        player_assignment,
        video_frames,
    ):
        """
        Detect both regular shots and dunks in video.
        """
        shot_events_per_frame = [-1] * len(ball_tracks)
        total_shots_detected = 0
        dunks_detected = 0

        print(
            f"Starting ENHANCED shot detection (regular + dunks) for {len(ball_tracks)} frames..."
        )
        print(
            f"Regular shot thresholds: overlap_primary={self.primary_overlap_threshold}, overlap_secondary={self.secondary_overlap_threshold}"
        )
        print(
            f"Dunk thresholds: overlap={self.dunk_overlap_threshold}, velocity={self.dunk_velocity_threshold}"
        )

        for frame_idx in range(len(ball_tracks)):
            # Get ball information
            ball_info = ball_tracks[frame_idx].get(1, {})
            ball_bbox = ball_info.get("bbox")

            if not ball_bbox:
                continue

            # Get court keypoints
            court_keypoints = []
            if frame_idx < len(court_keypoints_per_frame):
                court_keypoints = court_keypoints_per_frame[frame_idx]

            # Get hoop regions
            frame_shape = (
                video_frames[frame_idx].shape
                if frame_idx < len(video_frames)
                else (720, 1280, 3)
            )
            hoop_regions = self.get_multiple_hoop_regions(court_keypoints, frame_shape)

            # Enhanced detection
            shot_detected, detection_info = self.detect_shot_aggressive(
                ball_bbox, hoop_regions, frame_idx
            )

            if shot_detected:
                # Get player and team info
                shooter_id = -1
                if frame_idx < len(ball_possession):
                    shooter_id = ball_possession[frame_idx]

                shooter_team = -1
                if (
                    shooter_id != -1
                    and frame_idx < len(player_assignment)
                    and shooter_id in player_assignment[frame_idx]
                ):
                    shooter_team = player_assignment[frame_idx][shooter_id]

                # Fallback team assignment
                if shooter_team == -1:
                    shooter_team = (total_shots_detected % 2) + 1

                if self.update_shot_statistics(
                    shooter_id, shooter_team, frame_idx, detection_info
                ):
                    shot_events_per_frame[frame_idx] = shooter_team
                    total_shots_detected += 1

                    if detection_info.get("shot_type") == "dunk":
                        dunks_detected += 1

                    shot_type = detection_info.get("shot_type", "regular").upper()
                    print(
                        f"{shot_type} CONFIRMED #{total_shots_detected}: Frame {frame_idx}, Player {shooter_id}, Team {shooter_team}"
                    )

        print(f"\n=== FINAL ENHANCED DETECTION RESULTS ===")
        print(f"Total shots detected: {total_shots_detected}")
        print(f"Regular shots: {total_shots_detected - dunks_detected}")
        print(f"Dunks detected: {dunks_detected}")
        print(f"Team 1 shots: {self.team_shots[1]}")
        print(f"Team 2 shots: {self.team_shots[2]}")

        return shot_events_per_frame

    def print_detailed_debug(self, max_entries=20):
        """
        Print enhanced debug information including dunk analysis.
        """
        print(f"\n=== ENHANCED SHOT DETECTION DEBUG ===")
        print(f"Total frames analyzed: {len(self.debug_info)}")
        print(f"Dunk attempts analyzed: {len(self.dunk_attempts)}")

        if not self.debug_info:
            print("No debug information available!")
            return

        # Shot type statistics
        shot_types = {}
        for entry in self.debug_info:
            if entry["shot_detected"]:
                shot_type = entry.get("shot_type", "regular")
                shot_types[shot_type] = shot_types.get(shot_type, 0) + 1

        print(f"Detections by shot type:")
        for shot_type, count in shot_types.items():
            print(f"  - {shot_type}: {count}")

        # Regular debug info
        overlaps = [d["best_overlap"] for d in self.debug_info]
        proximities = [
            d["best_proximity"]
            for d in self.debug_info
            if d["best_proximity"] != float("inf")
        ]

        print(f"Overlap statistics:")
        print(f"  - Max overlap: {max(overlaps):.4f}")
        print(
            f"  - Dunk threshold ({self.dunk_overlap_threshold}): {len([o for o in overlaps if o > self.dunk_overlap_threshold])}"
        )

        if proximities:
            print(f"Proximity statistics:")
            print(f"  - Min distance: {min(proximities):.1f} pixels")
            print(
                f"  - Within dunk threshold ({self.dunk_proximity_threshold}): {len([p for p in proximities if p < self.dunk_proximity_threshold])}"
            )

        # Show recent significant activity
        print(f"\nLast {max_entries} frames with detections:")
        detected_frames = [d for d in self.debug_info if d["shot_detected"]]

        for entry in detected_frames[-max_entries:]:
            shot_type = entry.get("shot_type", "regular").upper()
            print(f"Frame {entry['frame']}: {shot_type} - {entry['detection_reason']}")
