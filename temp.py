import cv2
import numpy as np
from ultralytics import YOLO
import torch
import os

from configs import HOOP_DETECTOR_PATH, BALL_DETECTOR_PATH
from trackers import BallTracker


class BasketballAnalyzer:
    def __init__(self, model_path="yolov8n.pt", video_path=None, ball_model_path=None):
        """
        Initialize the basketball analyzer

        Args:
            model_path: Path to YOLO model file for hoop detection
            video_path: Path to video file (optional)
            ball_model_path: Path to YOLO model file for ball detection
        """
        self.model = YOLO(model_path)
        self.video_path = video_path

        # Initialize ball tracker if model path provided
        self.ball_tracker = BallTracker(ball_model_path) if ball_model_path else None

        # Define class names (adjust based on your trained model)
        self.class_names = {0: "Ball", 1: "Basketball Hoop", 2: "person"}

        # Colors for different objects
        self.colors = {
            "hoop": (255, 0, 0),  # Blue
            "ball": (0, 255, 255),  # Yellow
            "person": (255, 0, 255),  # Magenta
            "vector": (0, 255, 0),  # Green
        }

    def draw_downward_vector(
        self, frame, point, length=80, color=(0, 255, 0), thickness=3
    ):
        """
        Draw a vector pointing 90 degrees downward from a given point

        Args:
            frame: The video frame (OpenCV image)
            point: Tuple (x, y) - coordinates of the start point
            length: Length of the vector in pixels
            color: BGR color tuple
            thickness: Line thickness
        """
        x, y = int(point[0]), int(point[1])
        # Calculate endpoint - straight down from the start point
        end_point = (x, y + length)

        # Draw the arrowed line pointing downward
        cv2.arrowedLine(frame, (x, y), end_point, color, thickness, tipLength=0.3)

        # Optional: Add a small circle at the origin
        cv2.circle(frame, (x, y), 5, color, -1)

        return frame

    def draw_ball_trajectory(self, frame, ball_tracks, frame_num, trajectory_length=10):
        """Draw ball trajectory trail with proper type conversion"""
        if frame_num < len(ball_tracks):
            # Get recent positions for trajectory
            trajectory_points = []

            start_frame = max(0, frame_num - trajectory_length)
            for i in range(start_frame, frame_num + 1):
                if i < len(ball_tracks):
                    ball_data = ball_tracks[i].get(1, {})
                    if "bbox" in ball_data and len(ball_data["bbox"]) == 4:
                        bbox = ball_data["bbox"]
                        # Ensure proper integer conversion
                        center_x = int((float(bbox[0]) + float(bbox[2])) / 2)
                        center_y = int((float(bbox[1]) + float(bbox[3])) / 2)
                        trajectory_points.append((center_x, center_y))

            # Draw trajectory trail
            if len(trajectory_points) > 1:
                for i in range(1, len(trajectory_points)):
                    alpha = i / len(trajectory_points)  # Fade effect
                    thickness = max(1, int(3 * alpha))
                    color = (
                        int(255 * alpha),
                        int(255 * alpha),
                        0,
                    )  # Yellow to white fade

                    # Ensure points are tuples of integers
                    pt1 = trajectory_points[i - 1]
                    pt2 = trajectory_points[i]

                    # Double check that points are valid integers
                    try:
                        cv2.line(frame, pt1, pt2, color, thickness)
                    except Exception as e:
                        print(f"Error drawing trajectory line: {e}")
                        print(f"pt1: {pt1}, pt2: {pt2}")
                        continue

            # Draw current ball position
            if trajectory_points:
                current_pos = trajectory_points[-1]
                try:
                    cv2.circle(frame, current_pos, 8, (0, 255, 255), -1)  # Yellow ball
                    cv2.circle(
                        frame, current_pos, 10, (255, 255, 255), 2
                    )  # White outline
                except Exception as e:
                    print(f"Error drawing ball circle: {e}")

        return frame

    def draw_ball_tracks(self, frame, ball_tracks, frame_num):
        """Enhanced ball tracking visualization with trajectory"""
        # Draw trajectory first
        frame = self.draw_ball_trajectory(frame, ball_tracks, frame_num)

        # Draw current detection
        if frame_num < len(ball_tracks):
            ball_data = ball_tracks[frame_num].get(1, {})
            if "bbox" in ball_data:
                bbox = ball_data["bbox"]
                if len(bbox) == 4:
                    # Ensure integer conversion for all coordinates
                    try:
                        x1, y1, x2, y2 = [int(float(coord)) for coord in bbox]

                        # Draw bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), self.colors["ball"], 2)
                        # Add enhanced label with prediction indicator
                        label_text = "BALL (Tracked)"
                        if ball_data.get("predicted", False):
                            label_text = "BALL (Predicted)"

                        cv2.putText(
                            frame,
                            label_text,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            self.colors["ball"],
                            2,
                        )
                    except (ValueError, TypeError) as e:
                        print(f"Error converting bbox coordinates: {e}")
                        print(f"bbox: {bbox}")

        return frame

    def draw_detections(self, frame, results):
        """
        Draw bounding boxes and labels for detected objects

        Args:
            frame: Current video frame
            results: YOLO detection results
        """
        hoop_centers = []

        # Store all hoop detections to find the one with highest confidence
        hoop_detections = []
        other_detections = []

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    # Get confidence and class
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())

                    # Only process if confidence is above threshold
                    if confidence > 0.5:
                        # Calculate center point
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)
                        center = (center_x, center_y)

                        # Get class name and color
                        class_name = self.class_names.get(class_id, f"class_{class_id}")

                        detection_data = {
                            "bbox": (x1, y1, x2, y2),
                            "center": center,
                            "confidence": confidence,
                            "class_name": class_name,
                            "class_id": class_id,
                        }

                        if class_name == "Basketball Hoop":
                            hoop_detections.append(detection_data)
                        else:
                            other_detections.append(detection_data)

        # Process the hoop with highest confidence (only if > 70%)
        if hoop_detections:
            # Sort hoops by confidence and get the highest one
            best_hoop = max(hoop_detections, key=lambda x: x["confidence"])

            # Only show hoop if confidence > 80% (0.8)
            if best_hoop["confidence"] > 0.7:
                x1, y1, x2, y2 = best_hoop["bbox"]
                center = best_hoop["center"]
                confidence = best_hoop["confidence"]
                color = self.colors["hoop"]

                hoop_centers.append(center)

                # Draw bounding box for hoop
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Draw downward vector from hoop center
                self.draw_downward_vector(
                    frame,
                    center,
                    length=100,
                    color=self.colors["vector"],
                    thickness=3,
                )

                # Add hoop label
                label = f"HOOP {confidence:.2f}"
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

        # Process other detections (only if ball tracker is not used)
        if not self.ball_tracker:
            for detection in other_detections:
                x1, y1, x2, y2 = detection["bbox"]
                center = detection["center"]
                confidence = detection["confidence"]
                class_name = detection["class_name"]

                if class_name == "Ball":
                    color = self.colors["ball"]
                    # Draw bounding box for ball
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    # Draw center point for ball
                    cv2.circle(frame, center, 3, color, -1)

                    # Add ball label
                    label = f"BALL {confidence:.2f}"
                    cv2.putText(
                        frame,
                        label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

                elif class_name == "Players":
                    color = self.colors["person"]
                    # Draw bounding box for person
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

                    # Add person label
                    label = f"PLAYER {confidence:.2f}"
                    cv2.putText(
                        frame,
                        label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

        return frame, hoop_centers

    def process_video_with_ball_tracking(
        self,
        output_path="output_with_ball_tracking.mp4",
        use_ball_stub=False,
        ball_stub_path=None,
    ):
        """Process video with both hoop detection and ball tracking"""
        if self.video_path is None:
            print("No video path provided!")
            return

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print(f"Error opening video file: {self.video_path}")
            return

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")

        # Read all frames for ball tracking
        frames = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)

        # Get ball tracks if ball tracker is available
        ball_tracks = []
        if self.ball_tracker:
            print("Processing ball tracking...")

            # Set proper stub path if not provided
            if ball_stub_path is None:
                ball_stub_path = "stubs/ball_tracks.pkl"

            ball_tracks = self.ball_tracker.get_object_tracks(
                frames, read_from_stub=use_ball_stub, stub_path=ball_stub_path
            )
            print("Applying Kalman filter to ball tracks...")
            ball_tracks = self.ball_tracker.remove_wrong_detections(ball_tracks)
            ball_tracks = self.ball_tracker.interpolate_ball_positions(ball_tracks)

        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print("Processing frames with hoop detection and ball tracking...")
        for frame_count, frame in enumerate(frames):
            # Run hoop detection
            results = self.model(frame, verbose=False)
            frame, hoop_centers = self.draw_detections(frame, results)

            # Draw ball tracks if available
            if ball_tracks:
                frame = self.draw_ball_tracks(frame, ball_tracks, frame_count)

            # Add frame info
            info_text = (
                f"Frame: {frame_count + 1}/{total_frames} | Hoops: {len(hoop_centers)}"
            )
            cv2.putText(
                frame,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            out.write(frame)

            if (frame_count + 1) % 30 == 0:
                print(f"Processed {frame_count + 1}/{total_frames} frames")

        cap.release()
        out.release()
        cv2.destroyAllWindows()
        print(f"Video processing complete! Output saved to: {output_path}")

    def process_video(self, output_path="output_with_vectors.mp4"):
        """Process video file and add downward vectors to detected hoops"""
        if self.ball_tracker:
            self.process_video_with_ball_tracking(output_path)
        else:
            # Original implementation without ball tracking
            if self.video_path is None:
                print("No video path provided!")
                return

            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                print(f"Error opening video file: {self.video_path}")
                return

            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            print(
                f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames"
            )

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            frame_count = 0
            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame_count += 1
                    results = self.model(frame, verbose=False)
                    frame, hoop_centers = self.draw_detections(frame, results)

                    info_text = f"Frame: {frame_count}/{total_frames} | Hoops: {len(hoop_centers)}"
                    cv2.putText(
                        frame,
                        info_text,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )

                    out.write(frame)

                    if frame_count % 30 == 0:
                        print(f"Processed {frame_count}/{total_frames} frames")

            except KeyboardInterrupt:
                print("Processing interrupted by user")
            finally:
                cap.release()
                out.release()
                cv2.destroyAllWindows()
                print(f"Video processing complete! Output saved to: {output_path}")

    def process_webcam(self):
        """Process webcam feed in real-time with downward vectors"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error opening webcam!")
            return

        print("Starting webcam analysis. Press 'q' to quit.")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = self.model(frame, verbose=False)
                frame, hoop_centers = self.draw_detections(frame, results)

                info_text = f"Hoops detected: {len(hoop_centers)}"
                cv2.putText(
                    frame,
                    info_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("Basketball Analysis - Webcam", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        except KeyboardInterrupt:
            print("Webcam analysis interrupted")
        finally:
            cap.release()
            cv2.destroyAllWindows()


# Usage examples
if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("output_videos", exist_ok=True)
    os.makedirs("stubs", exist_ok=True)

    # Example 1: Process video with both hoop detection and ball tracking
    analyzer = BasketballAnalyzer(
        model_path=HOOP_DETECTOR_PATH,  # Hoop detection model
        video_path="input_videos/video_2.mp4",  # Input video
        ball_model_path=BALL_DETECTOR_PATH,  # Ball detection model (same or different)
    )

    # Process with ball tracking
    analyzer.process_video("output_videos/output_with_ball_tracking.mp4")

    # Example 2: Process video with only hoop detection (original functionality)
    # analyzer_hoop_only = BasketballAnalyzer(
    #     model_path=HOOP_DETECTOR_PATH,
    #     video_path="input_videos/video_6.mp4"
    #     # No ball_model_path means no ball tracking
    # )

    # analyzer_hoop_only.process_video("output_videos/output_hoop_only.mp4")
