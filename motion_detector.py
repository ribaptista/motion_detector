#!/usr/bin/env python3
"""
Video Motion Detection with Polygon Region of Interest
Loads an MP4 video and detects motion within a specified polygon region.
"""

import cv2
import numpy as np
import json
import os
import time
from typing import List, Tuple


class MotionDetector:
    def __init__(self, config_path: str = "config.json"):
        """Initialize the motion detector with config file."""
        self.load_config(config_path)
        self.motion_detected = False
        self.motion_start_time = None
        self.motion_duration = 0

        # Initialize background subtractor
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=True
        )

        # Previous frame for frame differencing
        self.prev_gray = None

    def load_config(self, config_path: str):
        """Load configuration from JSON file."""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, "r") as f:
            config = json.load(f)

        self.video_path = config.get("video_path", "video.mp4")
        self.polygon_points = np.array(config.get("polygon_points", []), dtype=np.int32)
        self.detection_threshold = config.get("detection_threshold", 30)
        self.min_contour_area = config.get("min_contour_area", 500)
        self.motion_sensitivity = config.get("motion_sensitivity", 0.02)

    def create_polygon_mask(self, frame_shape: Tuple[int, int]) -> np.ndarray:
        """Create a mask for the polygon region."""
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [self.polygon_points], 255)
        return mask

    def detect_motion_in_polygon(
        self, frame: np.ndarray, mask: np.ndarray
    ) -> Tuple[bool, float]:
        """
        Detect motion within the polygon using multiple methods.
        Returns (motion_detected, motion_percentage)
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        # Method 1: Background subtraction
        fg_mask = self.bg_subtractor.apply(frame)
        fg_mask = cv2.threshold(fg_mask, 244, 255, cv2.THRESH_BINARY)[1]

        # Method 2: Frame differencing
        frame_diff = np.zeros_like(gray)
        if self.prev_gray is not None:
            frame_diff = cv2.absdiff(self.prev_gray, gray)
            _, frame_diff = cv2.threshold(
                frame_diff, self.detection_threshold, 255, cv2.THRESH_BINARY
            )

        self.prev_gray = gray.copy()

        # Combine both methods
        motion_mask = cv2.bitwise_or(fg_mask, frame_diff)

        # Apply polygon mask
        motion_in_polygon = cv2.bitwise_and(motion_mask, mask)

        # Morphological operations to reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        motion_in_polygon = cv2.morphologyEx(motion_in_polygon, cv2.MORPH_OPEN, kernel)
        motion_in_polygon = cv2.morphologyEx(motion_in_polygon, cv2.MORPH_CLOSE, kernel)

        # Find contours
        contours, _ = cv2.findContours(
            motion_in_polygon, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Calculate motion percentage
        polygon_area = cv2.contourArea(self.polygon_points)
        motion_area = sum(
            cv2.contourArea(c)
            for c in contours
            if cv2.contourArea(c) > self.min_contour_area
        )
        motion_percentage = motion_area / polygon_area if polygon_area > 0 else 0

        # Determine if significant motion detected
        significant_motion = motion_percentage > self.motion_sensitivity

        return significant_motion, motion_percentage, contours

    def draw_overlay(
        self,
        frame: np.ndarray,
        motion_detected: bool,
        motion_percentage: float,
        contours: List,
    ) -> np.ndarray:
        """Draw polygon overlay and motion indicators on frame."""
        overlay = frame.copy()

        # Draw polygon
        color = (0, 0, 255) if motion_detected else (0, 255, 0)
        cv2.polylines(overlay, [self.polygon_points], True, color, 2)

        # Fill polygon with semi-transparent color
        if motion_detected:
            temp = overlay.copy()
            cv2.fillPoly(temp, [self.polygon_points], (0, 0, 255))
            cv2.addWeighted(temp, 0.2, overlay, 0.8, 0, overlay)

        # Draw contours if motion detected
        if motion_detected and len(contours) > 0:
            for contour in contours:
                if cv2.contourArea(contour) > self.min_contour_area:
                    x, y, w, h = cv2.boundingRect(contour)
                    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 255), 2)

        # Add text overlay
        status_text = "MOTION DETECTED!" if motion_detected else "Monitoring..."
        status_color = (0, 0, 255) if motion_detected else (0, 255, 0)

        # Background for text
        cv2.rectangle(overlay, (10, 10), (400, 100), (0, 0, 0), -1)
        cv2.rectangle(overlay, (10, 10), (400, 100), status_color, 2)

        # Status text
        cv2.putText(
            overlay, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2
        )

        # Motion percentage
        percentage_text = f"Activity: {motion_percentage * 100:.1f}%"
        cv2.putText(
            overlay,
            percentage_text,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        return overlay

    def run(self):
        """Main loop to process video and detect motion."""
        # Open video file
        if not os.path.exists(self.video_path):
            print(f"Error: Video file not found: {self.video_path}")
            print(
                "Please update the 'video_path' in config.json with a valid MP4 file."
            )
            return

        cap = cv2.VideoCapture(self.video_path)

        if not cap.isOpened():
            print(f"Error: Could not open video file: {self.video_path}")
            return

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video loaded: {self.video_path}")
        print(f"FPS: {fps}, Total frames: {total_frames}")
        print("Press 'q' to quit, 'r' to restart, 'p' to pause/resume")

        frame_count = 0
        paused = False
        frame_time = 1.0 / fps  # Target time per frame in seconds

        while True:
            if not paused:
                start_time = time.time()

                ret, frame = cap.read()

                if not ret:
                    print("End of video. Restarting...")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.prev_gray = None
                    frame_count = 0
                    continue

                frame_count += 1

                # Create polygon mask
                mask = self.create_polygon_mask(frame.shape)

                # Detect motion
                motion_detected, motion_percentage, contours = (
                    self.detect_motion_in_polygon(frame, mask)
                )

                # Track motion duration
                if motion_detected:
                    if not self.motion_detected:
                        self.motion_start_time = frame_count / fps
                        print(f"\n[{self.motion_start_time:.2f}s] Motion started!")
                    self.motion_detected = True
                else:
                    if self.motion_detected:
                        motion_end_time = frame_count / fps
                        self.motion_duration = motion_end_time - self.motion_start_time
                        print(
                            f"[{motion_end_time:.2f}s] Motion ended. Duration: {self.motion_duration:.2f}s"
                        )
                    self.motion_detected = False

                # Draw overlay
                output_frame = self.draw_overlay(
                    frame, motion_detected, motion_percentage, contours
                )

                # Display frame
                cv2.imshow("Motion Detection", output_frame)

                # Calculate elapsed time and wait appropriately
                elapsed_time = time.time() - start_time
                wait_time = max(1, int((frame_time - elapsed_time) * 1000))
            else:
                wait_time = 10

            # Check if window was closed
            if cv2.getWindowProperty("Motion Detection", cv2.WND_PROP_VISIBLE) < 1:
                break

            # Handle keyboard input
            key = cv2.waitKey(wait_time) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("r"):
                print("\nRestarting video...")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.prev_gray = None
                frame_count = 0
            elif key == ord("p"):
                paused = not paused
                print("\nPaused" if paused else "\nResumed")

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("\nProgram terminated.")


def main():
    """Entry point for the motion detection program."""
    try:
        detector = MotionDetector("config.json")
        detector.run()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("\nPlease ensure config.json exists in the same directory.")
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
