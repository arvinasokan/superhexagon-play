"""Visualize the polar transform pipeline in real time.

Shows side-by-side: raw capture, grayscale, binary threshold, polar transform.
Play the game manually while running this to verify the pipeline.
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from capture.screen_capture import ScreenCapture
from processing.frame_processor import FrameProcessor
from config import Config


def main():
    print("=== Polar Transform Visualization ===\n")
    print("Press 'q' to quit, 'r' to recalibrate center detection.\n")

    config = Config()
    cap = ScreenCapture()
    proc = FrameProcessor(
        obs_width=config.OBS_WIDTH,
        obs_height=config.OBS_HEIGHT,
    )

    while True:
        frame_bgr = cap.grab_frame()

        # Step through pipeline
        gray = proc.to_grayscale(frame_bgr)
        cropped = proc.crop_square(gray)

        if not proc._initialized:
            proc._initialize(cropped)

        binary = proc.threshold(cropped)
        polar = proc.polar_transform(binary)

        # Build visualization
        display_size = 300

        # Resize each for display
        gray_display = cv2.resize(cropped, (display_size, display_size))
        binary_display = cv2.resize(binary, (display_size, display_size))

        # Draw center point on grayscale
        if proc.center:
            scale_x = display_size / cropped.shape[1]
            scale_y = display_size / cropped.shape[0]
            cx = int(proc.center[0] * scale_x)
            cy = int(proc.center[1] * scale_y)
            cv2.circle(gray_display, (cx, cy), 5, 255, -1)
            cv2.circle(gray_display, (cx, cy), int(proc.max_radius * scale_x), 255, 1)

        # Polar: scale up for visibility
        polar_display = cv2.resize(
            polar, (display_size * 2, display_size // 2),
            interpolation=cv2.INTER_NEAREST,
        )

        # Stack displays
        top_row = np.hstack([gray_display, binary_display])
        # Pad polar to match width
        pad_w = top_row.shape[1] - polar_display.shape[1]
        if pad_w > 0:
            polar_display = np.pad(
                polar_display, ((0, 0), (0, pad_w)), mode="constant"
            )
        elif pad_w < 0:
            polar_display = polar_display[:, :top_row.shape[1]]

        combined = np.vstack([top_row, polar_display])

        # Add labels
        cv2.putText(combined, "Grayscale + Center", (5, 20),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
        cv2.putText(combined, "Binary (Otsu)", (display_size + 5, 20),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
        cv2.putText(combined, "Polar Transform (angle x radius)", (5, display_size + 20),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)

        cv2.imshow("Pipeline Visualization", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            print("Recalibrating center...")
            proc._initialized = False
            proc.center = None

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
