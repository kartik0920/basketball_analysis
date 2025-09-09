"""
Kalman Filter Enhanced Basketball Shot Detection System

This implementation integrates a sophisticated Kalman filter into basketball shot detection
to provide smoother tracking, better handling of missing detections, and physics-aware
motion modeling for both regular shots and dunks.

Key Features:
- 6D state vector: position, velocity, acceleration
- Physics-aware motion model with gravity effects
- Robust handling of missing detections
- Confidence-based adaptive thresholding
- Enhanced trajectory analysis for shot classification
- Comprehensive debug and monitoring capabilities

Author: Basketball Analytics System
Version: 2.0 (Kalman Enhanced)
"""

import numpy as np
import math


def get_center_of_bbox(bbox):
    """Helper function to get center of bounding box."""
    if not bbox:
        return None
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def measure_distance(pos1, pos2):
    """Helper function to measure distance between two positions."""
    if not pos1 or not pos2:
        return float("inf")
    return math.sqrt((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2)


class BasketballKalmanFilter:
    """
    Enhanced Kalman Filter specifically designed for basketball tracking and shot detection.

    State Vector: [x, y, vx, vy, ax, ay] - position, velocity, and acceleration in 2D
    This 6-dimensional state allows for better tracking of basketball physics including gravity effects.
    """

    def __init__(self, dt=1 / 30.0, process_noise_cov=1e-2, measurement_noise_cov=1e-1):
        """
        Initialize the Kalman Filter for basketball tracking.

        Args:
            dt (float): Time step between frames (1/fps)
            process_noise_cov (float): Process noise covariance
            measurement_noise_cov (float): Measurement noise covariance
        """
        self.dt = dt
        self.initialized = False

        # State: [x, y, vx, vy, ax, ay] (6 dimensions)
        self.state = np.zeros((6, 1))

        # State transition matrix (A) - models constant acceleration motion
        self.A = np.array(
            [
                [1, 0, self.dt, 0, 0.5 * self.dt**2, 0],
                [0, 1, 0, self.dt, 0, 0.5 * self.dt**2],
                [0, 0, 1, 0, self.dt, 0],
                [0, 0, 0, 1, 0, self.dt],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )

        # Measurement matrix (H) - we can only observe position
        self.H = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], dtype=np.float32)

        # Process noise covariance matrix (Q)
        self.Q = np.eye(6) * process_noise_cov
        # Give more weight to acceleration uncertainty (gravity effects)
        self.Q[4, 4] *= 5  # x acceleration
        self.Q[5, 5] *= 10  # y acceleration (gravity)

        # Measurement noise covariance matrix (R)
        self.R = np.eye(2) * measurement_noise_cov

        # Error covariance matrix - initialize with high uncertainty
        self.P = np.eye(6) * 1000

        # Storage for tracking history
        self.trajectory_history = []
        self.prediction_history = []
        self.confidence_history = []

    def initialize(self, initial_position):
        """
        Initialize the filter with the first detected ball position.
        """
        x, y = initial_position

        # Initialize state: [x, y, vx=0, vy=0, ax=0, ay=gravity]
        gravity_pixels = 9.8 * (self.dt**2) * 30  # Convert gravity to pixels/frame^2

        self.state = np.array(
            [[x], [y], [0], [0], [0], [gravity_pixels]], dtype=np.float32
        )
        self.initialized = True
        self.trajectory_history.append((x, y))

    def predict(self):
        """Predict the next state of the basketball."""
        if not self.initialized:
            return None

        # Prediction step: x_k = A * x_{k-1}
        self.state = self.A @ self.state

        # Update error covariance: P_k = A * P_{k-1} * A^T + Q
        self.P = self.A @ self.P @ self.A.T + self.Q

        predicted_pos = (int(self.state[0, 0]), int(self.state[1, 0]))
        self.prediction_history.append(predicted_pos)
        return predicted_pos

    def update(self, measurement=None):
        """Update the filter with a new measurement (or handle missing measurements)."""
        if not self.initialized:
            if measurement:
                self.initialize(measurement)
                return measurement
            return None

        if measurement is not None:
            # We have a measurement - perform correction step
            z = np.array([[measurement[0]], [measurement[1]]], dtype=np.float32)

            # Innovation: y = z - H * x
            y = z - self.H @ self.state

            # Innovation covariance: S = H * P * H^T + R
            S = self.H @ self.P @ self.H.T + self.R

            # Kalman gain: K = P * H^T * S^{-1}
            K = self.P @ self.H.T @ np.linalg.inv(S)

            # Update state: x = x + K * y
            self.state = self.state + K @ y

            # Update error covariance: P = (I - K * H) * P
            I = np.eye(6)
            self.P = (I - K @ self.H) @ self.P

            estimated_pos = (int(self.state[0, 0]), int(self.state[1, 0]))

            # Calculate confidence based on innovation
            innovation_magnitude = np.linalg.norm(y)
            confidence = max(0, 1 - innovation_magnitude / 100)

        else:
            # No measurement - use prediction only and increase uncertainty
            estimated_pos = (
                self.prediction_history[-1] if self.prediction_history else None
            )
            confidence = (
                max(0, self.confidence_history[-1] - 0.1)
                if self.confidence_history
                else 0.5
            )

            # Increase process noise when we lose the ball
            self.Q *= 1.02  # Smaller increment to avoid instability

        if estimated_pos:
            self.trajectory_history.append(estimated_pos)
            self.confidence_history.append(confidence)

        return estimated_pos

    def get_velocity(self):
        """Get the current velocity estimate."""
        if not self.initialized:
            return (0, 0)
        return (float(self.state[2, 0]), float(self.state[3, 0]))

    def get_acceleration(self):
        """Get the current acceleration estimate."""
        if not self.initialized:
            return (0, 0)
        return (float(self.state[4, 0]), float(self.state[5, 0]))

    def get_trajectory_analysis(self, window_size=10):
        """Analyze the recent trajectory for shot detection characteristics."""
        if len(self.trajectory_history) < 3:
            return {"valid": False, "reason": "insufficient_data"}

        recent_positions = self.trajectory_history[-window_size:]
        recent_confidence = (
            self.confidence_history[-window_size:]
            if self.confidence_history
            else [1.0] * len(recent_positions)
        )

        # Calculate instantaneous velocities from position differences
        velocities = []
        for i in range(1, len(recent_positions)):
            dx = recent_positions[i][0] - recent_positions[i - 1][0]
            dy = recent_positions[i][1] - recent_positions[i - 1][1]
            speed = math.sqrt(dx**2 + dy**2)
            velocities.append(speed)

        if not velocities:
            return {"valid": False, "reason": "no_velocity_data"}

        # Get current estimates from Kalman filter
        current_vel = self.get_velocity()
        current_acc = self.get_acceleration()

        analysis = {
            "valid": True,
            "avg_speed": np.mean(velocities),
            "max_speed": np.max(velocities),
            "current_velocity": current_vel,
            "current_acceleration": current_acc,
            "avg_confidence": np.mean(recent_confidence),
            "trajectory_length": len(recent_positions),
            "vertical_movement": recent_positions[-1][1] - recent_positions[0][1],
            "horizontal_movement": recent_positions[-1][0] - recent_positions[0][0],
        }

        # Shot type classification based on Kalman estimates
        speed_magnitude = math.sqrt(current_vel[0] ** 2 + current_vel[1] ** 2)

        if speed_magnitude > 15 and current_vel[1] > 10:  # Fast downward movement
            analysis["shot_type"] = "dunk"
            analysis["dunk_confidence"] = min(1.0, speed_magnitude / 20)
        elif (
            current_vel[1] > 0 and analysis["vertical_movement"] > 5
        ):  # Downward trajectory
            analysis["shot_type"] = "regular_shot"
            analysis["shot_confidence"] = analysis["avg_confidence"]
        else:
            analysis["shot_type"] = "unknown"
            analysis["shot_confidence"] = 0.0

        return analysis

    def reset(self):
        """Reset the filter for a new tracking sequence."""
        self.initialized = False
        self.trajectory_history = []
        self.prediction_history = []
        self.confidence_history = []

        # Reset covariances
        self.P = np.eye(6) * 1000
        self.Q = np.eye(6) * 1e-2
        self.Q[4, 4] *= 5
        self.Q[5, 5] *= 10


class ShotDetector:
    """
    Enhanced shot detector that handles both regular shots and dunks with Kalman filtering.
    """

    def __init__(
        self,
        hoop_keypoint_idx=None,
        # Regular shot thresholds
        primary_overlap_threshold=0.05,
        secondary_overlap_threshold=0.01,
        proximity_threshold=100,
        # Dunk-specific thresholds
        dunk_overlap_threshold=0.3,
        dunk_velocity_threshold=15,
        dunk_proximity_threshold=80,
        trajectory_frames=5,
        shot_cooldown=20,
        # Kalman filter parameters
        kalman_dt=1 / 30.0,
        kalman_process_noise=1e-2,
        kalman_measurement_noise=1e-1,
    ):
        """Initialize with parameters for both regular shots and dunks, plus Kalman filtering."""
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
        self.large_hoop_size = (200, 120)
        self.medium_hoop_size = (150, 100)
        self.small_hoop_size = (100, 80)

        # Kalman filter for ball tracking
        self.kalman_filter = BasketballKalmanFilter(
            dt=kalman_dt,
            process_noise_cov=kalman_process_noise,
            measurement_noise_cov=kalman_measurement_noise,
        )

        # Ball tracking - keeping both for compatibility and debugging
        self.ball_positions_history = []
        self.kalman_positions_history = []
        self.max_history = 25

        # Shot statistics
        self.team_shots = {1: 0, 2: 0}
        self.player_shots = {}
        self.shot_events = []
        self.last_shot_frame = -100

        # Enhanced debug tracking
        self.debug_info = []
        self.dunk_attempts = []
        self.kalman_debug_info = []

    def update_ball_tracking_with_kalman(self, ball_bbox, frame_idx):
        """Update ball tracking using Kalman filter for smoother trajectory estimation."""
        # Extract ball center position from bbox
        ball_center = None
        if ball_bbox:
            ball_center = get_center_of_bbox(ball_bbox)

        # Kalman filter prediction and update
        predicted_pos = self.kalman_filter.predict()
        filtered_pos = self.kalman_filter.update(ball_center)

        # Get trajectory analysis from Kalman filter
        kalman_analysis = self.kalman_filter.get_trajectory_analysis(window_size=8)

        # Calculate confidence
        confidence = (
            kalman_analysis.get("avg_confidence", 0.5)
            if kalman_analysis["valid"]
            else 0.1
        )

        # Update tracking histories
        if ball_center:
            self.ball_positions_history.append(ball_center)
        if filtered_pos:
            self.kalman_positions_history.append(filtered_pos)

        # Maintain history limits
        if len(self.ball_positions_history) > self.max_history:
            self.ball_positions_history.pop(0)
        if len(self.kalman_positions_history) > self.max_history:
            self.kalman_positions_history.pop(0)

        # Store Kalman debug info
        velocity = self.kalman_filter.get_velocity()
        acceleration = self.kalman_filter.get_acceleration()

        kalman_debug = {
            "frame": frame_idx,
            "raw_detection": ball_center,
            "predicted_position": predicted_pos,
            "filtered_position": filtered_pos,
            "velocity": velocity,
            "acceleration": acceleration,
            "confidence": confidence,
            "trajectory_analysis": kalman_analysis,
        }
        self.kalman_debug_info.append(kalman_debug)

        return filtered_pos, confidence, kalman_analysis

    def get_multiple_hoop_regions(self, court_keypoints, frame_shape):
        """Generate multiple hoop regions optimized for both shots and dunks."""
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

        # Strategy 2: Multiple estimated positions
        estimated_positions = [
            (0.85, 0.12, 0.28),
            (0.15, 0.12, 0.28),
            (0.85, 0.20, 0.35),
            (0.15, 0.20, 0.35),
        ]

        for i, (x_ratio, y_ratio_top, y_ratio_bottom) in enumerate(estimated_positions):
            hoop_x = int(frame_width * x_ratio)
            hoop_y_center = int(frame_height * ((y_ratio_top + y_ratio_bottom) / 2))

            w, h = self.large_hoop_size
            h = int(h * 1.5)  # Taller for dunk detection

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
        """Calculate overlap and proximity with enhanced precision."""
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

    def analyze_dunk_pattern_enhanced(
        self, recent_positions, hoop_center, kalman_analysis
    ):
        """Analyze ball movement pattern for dunk characteristics using Kalman filter data."""
        if len(recent_positions) < 4:
            return {"is_dunk": False, "confidence": 0, "pattern": "insufficient_data"}

        # Original velocity-based analysis
        velocities = []
        vertical_velocities = []

        for i in range(1, len(recent_positions)):
            dx = recent_positions[i][0] - recent_positions[i - 1][0]
            dy = recent_positions[i][1] - recent_positions[i - 1][1]
            velocity = math.sqrt(dx * dx + dy * dy)
            velocities.append(velocity)
            vertical_velocities.append(dy)

        if not velocities:
            return {"is_dunk": False, "confidence": 0, "pattern": "no_velocity"}

        # Calculate traditional metrics
        avg_velocity = sum(velocities) / len(velocities)
        max_velocity = max(velocities)
        avg_vertical_velocity = sum(vertical_velocities) / len(vertical_velocities)
        max_downward_velocity = max(vertical_velocities)

        # Enhanced analysis using Kalman filter estimates
        dunk_indicators = 0
        pattern_type = "regular_shot"

        # Get Kalman velocity and acceleration estimates
        kalman_vel = (
            kalman_analysis.get("current_velocity", (0, 0))
            if kalman_analysis["valid"]
            else (0, 0)
        )
        kalman_acc = (
            kalman_analysis.get("current_acceleration", (0, 0))
            if kalman_analysis["valid"]
            else (0, 0)
        )
        kalman_speed = math.sqrt(kalman_vel[0] ** 2 + kalman_vel[1] ** 2)

        # Enhanced dunk detection using Kalman estimates
        if kalman_analysis["valid"]:
            if kalman_speed > self.dunk_velocity_threshold:
                dunk_indicators += 3

            if kalman_vel[1] > 12:  # Fast downward movement
                dunk_indicators += 3
                pattern_type = "kalman_fast_dunk"

            if kalman_acc[1] > 5:  # Accelerating downward
                dunk_indicators += 2

        # Traditional indicators (lower weights)
        if max_velocity > self.dunk_velocity_threshold:
            dunk_indicators += 1

        if avg_vertical_velocity > 8:
            dunk_indicators += 1

        if max_downward_velocity > 12:
            dunk_indicators += 2

        # Proximity check
        ball_center = recent_positions[-1]
        distance_to_hoop = measure_distance(ball_center, hoop_center)

        if distance_to_hoop < self.dunk_proximity_threshold and kalman_speed > 10:
            dunk_indicators += 2

        # Determine if it's likely a dunk
        is_dunk = dunk_indicators >= 5
        confidence = min(dunk_indicators / 10.0, 1.0)

        return {
            "is_dunk": is_dunk,
            "confidence": confidence,
            "pattern": pattern_type,
            "avg_velocity": avg_velocity,
            "max_velocity": max_velocity,
            "kalman_speed": kalman_speed,
            "kalman_velocity": kalman_vel,
            "kalman_acceleration": kalman_acc,
            "indicators": dunk_indicators,
        }

    def analyze_regular_shot_trajectory_enhanced(
        self, recent_positions, kalman_analysis
    ):
        """Analyze trajectory for regular shot patterns using Kalman filter data."""
        if len(recent_positions) < 3:
            return {"valid": False, "score": 0}

        trajectory_info = {
            "valid": False,
            "score": 0,
            "downward_movement": 0,
            "velocity_change": 0,
            "arc_quality": 0,
        }

        # Traditional analysis
        y_positions = [pos[1] for pos in recent_positions]
        total_vertical = y_positions[-1] - y_positions[0]
        trajectory_info["downward_movement"] = total_vertical

        # Calculate velocity changes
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

        # Enhanced analysis using Kalman filter
        score = 0

        if kalman_analysis["valid"]:
            kalman_vel = kalman_analysis.get("current_velocity", (0, 0))
            kalman_speed = math.sqrt(kalman_vel[0] ** 2 + kalman_vel[1] ** 2)

            # Moderate speed (regular shots are typically slower than dunks)
            if 3 < kalman_speed < 12:
                score += 3

            # Moderate downward movement
            if 0 < kalman_vel[1] < 10:
                score += 3

            # High confidence from Kalman tracking
            if kalman_analysis.get("avg_confidence", 0) > 0.7:
                score += 2

        # Traditional scoring
        if 5 < total_vertical < 40:
            score += 2

        if trajectory_info["velocity_change"] < -2:
            score += 1

        trajectory_info["score"] = score
        trajectory_info["valid"] = score >= 4

        return trajectory_info

    def detect_shot_aggressive(self, ball_bbox, hoop_regions, frame_idx):
        """Enhanced shot detection using Kalman filter for improved accuracy."""
        if not hoop_regions:
            return False, {}

        # Update ball tracking with Kalman filter
        filtered_pos, confidence, kalman_analysis = (
            self.update_ball_tracking_with_kalman(ball_bbox, frame_idx)
        )

        # Check cooldown
        if frame_idx - self.last_shot_frame < self.shot_cooldown:
            return False, {}

        if not filtered_pos:
            return False, {}

        # Create synthetic bbox from filtered position
        bbox_size = 20
        synthetic_bbox = (
            filtered_pos[0] - bbox_size // 2,
            filtered_pos[1] - bbox_size // 2,
            filtered_pos[0] + bbox_size // 2,
            filtered_pos[1] + bbox_size // 2,
        )

        # Test all hoop regions using Kalman-filtered position
        best_detection = {
            "shot_detected": False,
            "best_overlap": 0,
            "best_proximity": float("inf"),
            "region_type": None,
            "detection_reason": None,
            "shot_type": "unknown",
            "confidence": confidence,
            "kalman_analysis": kalman_analysis,
        }

        for region in hoop_regions:
            overlap, proximity = self.calculate_overlap_and_proximity(
                synthetic_bbox, region
            )

            shot_detected = False
            detection_reason = None
            shot_type = "regular"

            # Enhanced dunk detection using Kalman analysis
            if len(self.kalman_positions_history) >= 4:
                dunk_analysis = self.analyze_dunk_pattern_enhanced(
                    self.kalman_positions_history[-6:],
                    region["center"],
                    kalman_analysis,
                )

                if dunk_analysis["is_dunk"] and dunk_analysis["confidence"] > 0.4:
                    if overlap > self.dunk_overlap_threshold * 0.6 or (
                        proximity < self.dunk_proximity_threshold and overlap > 0.05
                    ):
                        shot_detected = True
                        shot_type = "dunk"
                        detection_reason = f"kalman_dunk_conf_{dunk_analysis['confidence']:.2f}_speed_{dunk_analysis['kalman_speed']:.1f}"

                        self.dunk_attempts.append(
                            {
                                "frame": frame_idx,
                                "analysis": dunk_analysis,
                                "overlap": overlap,
                                "proximity": proximity,
                                "kalman_enhanced": True,
                            }
                        )

            # Enhanced regular shot detection using Kalman analysis
            if (
                not shot_detected
                and len(self.kalman_positions_history) >= self.trajectory_frames
            ):
                trajectory = self.analyze_regular_shot_trajectory_enhanced(
                    self.kalman_positions_history[-self.trajectory_frames :],
                    kalman_analysis,
                )

                if trajectory["valid"]:
                    confidence_multiplier = 1 + confidence * 0.3

                    if (
                        overlap > self.primary_overlap_threshold / confidence_multiplier
                        or (
                            overlap
                            > self.secondary_overlap_threshold / confidence_multiplier
                            and proximity
                            < self.proximity_threshold * confidence_multiplier
                        )
                    ):

                        shot_detected = True
                        shot_type = "regular"
                        detection_reason = f"kalman_trajectory_score_{trajectory['score']}_conf_{confidence:.2f}"

            # Fallback: Traditional detection with Kalman confidence boost
            if not shot_detected:
                confidence_boost = 1 + confidence * 0.2

                if overlap > self.primary_overlap_threshold / confidence_boost:
                    shot_detected = True
                    detection_reason = (
                        f"kalman_boosted_overlap_{overlap:.3f}_conf_{confidence:.2f}"
                    )
                elif (
                    overlap > self.secondary_overlap_threshold / confidence_boost
                    and proximity < self.proximity_threshold * confidence_boost
                ):
                    shot_detected = True
                    detection_reason = f"kalman_boosted_proximity_{proximity:.1f}_conf_{confidence:.2f}"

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
                        "confidence": confidence,
                        "kalman_analysis": kalman_analysis,
                    }
                )

        # Store debug info
        debug_entry = {
            "frame": frame_idx,
            "ball_center": get_center_of_bbox(ball_bbox) if ball_bbox else None,
            "kalman_filtered": filtered_pos,
            "kalman_confidence": confidence,
            "best_overlap": best_detection["best_overlap"],
            "best_proximity": best_detection["best_proximity"],
            "shot_detected": best_detection["shot_detected"],
            "detection_reason": best_detection["detection_reason"],
            "region_type": best_detection["region_type"],
            "shot_type": best_detection.get("shot_type", "regular"),
            "trajectory_length": len(self.kalman_positions_history),
        }
        self.debug_info.append(debug_entry)

        if best_detection["shot_detected"]:
            self.last_shot_frame = frame_idx
            shot_type = best_detection["shot_type"].upper()
            print(
                f"KALMAN-ENHANCED {shot_type} DETECTED at frame {frame_idx}: "
                f"{best_detection['detection_reason']} using {best_detection['region_type']}"
            )

        return best_detection["shot_detected"], best_detection

    def update_shot_statistics(self, player_id, team_id, frame_idx, detection_info):
        """Update shot statistics with enhanced shot type information."""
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

        # Record detailed shot event with Kalman information
        shot_event = {
            "frame": frame_idx,
            "player_id": effective_player_id,
            "team_id": team_id,
            "shot_type": detection_info.get("shot_type", "regular"),
            "detection_method": detection_info.get("detection_reason", "unknown"),
            "region_type": detection_info.get("region_type", "unknown"),
            "overlap": detection_info.get("best_overlap", 0),
            "proximity": detection_info.get("best_proximity", 0),
            "kalman_confidence": detection_info.get("confidence", 0),
            "kalman_enhanced": True,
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
        """Detect both regular shots and dunks in video using Kalman filtering."""
        shot_events_per_frame = [-1] * len(ball_tracks)
        total_shots_detected = 0
        dunks_detected = 0

        print(
            f"Starting KALMAN-ENHANCED shot detection for {len(ball_tracks)} frames..."
        )
        print(f"Kalman filter parameters: dt={self.kalman_filter.dt:.4f}")

        for frame_idx in range(len(ball_tracks)):
            # Get ball information
            ball_info = ball_tracks[frame_idx].get(1, {})
            ball_bbox = ball_info.get("bbox")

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

            # Kalman-enhanced detection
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
                    kalman_conf = detection_info.get("confidence", 0)

                    print(
                        f"KALMAN {shot_type} CONFIRMED #{total_shots_detected}: "
                        f"Frame {frame_idx}, Player {shooter_id}, Team {shooter_team}, "
                        f"Confidence {kalman_conf:.2f}"
                    )

        print(f"\n=== FINAL KALMAN-ENHANCED DETECTION RESULTS ===")
        print(f"Total shots detected: {total_shots_detected}")
        print(f"Regular shots: {total_shots_detected - dunks_detected}")
        print(f"Dunks detected: {dunks_detected}")
        print(f"Team 1 shots: {self.team_shots[1]}")
        print(f"Team 2 shots: {self.team_shots[2]}")

        if self.kalman_debug_info:
            avg_confidence = np.mean(
                [info.get("confidence", 0) for info in self.kalman_debug_info]
            )
            print(f"Average Kalman confidence: {avg_confidence:.3f}")

        return shot_events_per_frame

    def print_detailed_debug(self, max_entries=20):
        """Print detailed debug information including Kalman filter analysis."""
        print(f"\n=== KALMAN-ENHANCED SHOT DETECTION DEBUG ===")
        print(f"Total frames analyzed: {len(self.debug_info)}")
        print(f"Kalman debug entries: {len(self.kalman_debug_info)}")
        print(f"Dunk attempts analyzed: {len(self.dunk_attempts)}")

        if not self.debug_info:
            print("No debug information available!")
            return

        # Kalman filter statistics
        if self.kalman_debug_info:
            confidences = [entry["confidence"] for entry in self.kalman_debug_info]
            velocities = [
                entry["velocity"]
                for entry in self.kalman_debug_info
                if entry["velocity"]
            ]

            print(f"\nKalman Filter Performance:")
            print(f"  - Average confidence: {np.mean(confidences):.3f}")
            print(
                f"  - Confidence range: {np.min(confidences):.3f} - {np.max(confidences):.3f}"
            )

            if velocities:
                speeds = [math.sqrt(v[0] ** 2 + v[1] ** 2) for v in velocities]
                print(f"  - Average speed: {np.mean(speeds):.1f} pixels/frame")
                print(f"  - Max speed: {np.max(speeds):.1f} pixels/frame")

        # Shot type statistics
        shot_types = {}
        for entry in self.debug_info:
            if entry["shot_detected"]:
                shot_type = entry.get("shot_type", "regular")
                shot_types[shot_type] = shot_types.get(shot_type, 0) + 1

        print(f"\nDetections by shot type:")
        for shot_type, count in shot_types.items():
            print(f"  - {shot_type}: {count}")

        # Show recent detections
        print(f"\nLast {max_entries} frames with Kalman-enhanced detections:")
        detected_frames = [d for d in self.debug_info if d["shot_detected"]]

        for entry in detected_frames[-max_entries:]:
            shot_type = entry.get("shot_type", "regular").upper()
            kalman_conf = entry.get("kalman_confidence", 0)
            print(
                f"Frame {entry['frame']}: {shot_type} - {entry['detection_reason']}, "
                f"Kalman Conf: {kalman_conf:.2f}"
            )
