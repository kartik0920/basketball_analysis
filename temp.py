import cv2
import numpy as np
from ultralytics import YOLO
import torch

from configs import HOOP_DETECTOR_PATH


class BasketballAnalyzer:
    def __init__(self, model_path="yolov8n.pt", video_path=None):
        """
        Initialize the basketball analyzer

        Args:
            model_path: Path to YOLO model file
            video_path: Path to video file (optional)
        """
        self.model = YOLO(model_path)
        self.video_path = video_path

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

        # Process the hoop with highest confidence (only if > 95%)
        if hoop_detections:
            # Sort hoops by confidence and get the highest one
            best_hoop = max(hoop_detections, key=lambda x: x["confidence"])

            # Only show hoop if confidence > 95% (0.95)
            if best_hoop["confidence"] > 0.8:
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

        # Process other detections (balls and players)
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

    def process_video(self, output_path="output_with_vectors.mp4"):
        """
        Process video file and add downward vectors to detected hoops

        Args:
            output_path: Path for output video file
        """
        if self.video_path is None:
            print("No video path provided!")
            return

        # Open video capture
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

        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Run YOLO detection
                results = self.model(frame, verbose=False)

                # Draw detections and vectors
                frame, hoop_centers = self.draw_detections(frame, results)

                # Add frame info
                info_text = (
                    f"Frame: {frame_count}/{total_frames} | Hoops: {len(hoop_centers)}"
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

                # Write frame to output video
                out.write(frame)

                # Display progress
                if frame_count % 30 == 0:
                    print(f"Processed {frame_count}/{total_frames} frames")

                # Optional: Display frame (comment out for faster processing)
                # cv2.imshow('Basketball Analysis', frame)
                # if cv2.waitKey(1) & 0xFF == ord('q'):
                #     break

        except KeyboardInterrupt:
            print("Processing interrupted by user")

        finally:
            # Release everything
            cap.release()
            out.release()
            cv2.destroyAllWindows()

            print(f"Video processing complete! Output saved to: {output_path}")

    def process_webcam(self):
        """
        Process webcam feed in real-time with downward vectors
        """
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

                # Run YOLO detection
                results = self.model(frame, verbose=False)

                # Draw detections and vectors
                frame, hoop_centers = self.draw_detections(frame, results)

                # Add info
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

                # Show frame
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
    # Example 1: Process video file
    analyzer = BasketballAnalyzer(
        model_path=HOOP_DETECTOR_PATH,  # Replace with your model path
        video_path="input_videos/video_6.mp4",  # Replace with your video path
    )

    analyzer.process_video("output_videos/output_with_downward_vectors.mp4")
