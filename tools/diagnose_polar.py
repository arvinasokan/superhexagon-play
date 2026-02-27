"""Diagnostic: capture a live frame and analyze the polar image."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
from config import Config
from capture.screen_capture import ScreenCapture
from processing.frame_processor import FrameProcessor

config = Config()
sc = ScreenCapture()
fp = FrameProcessor(obs_width=config.OBS_WIDTH, obs_height=config.OBS_HEIGHT, center=config.POLAR_CENTER)

frame = sc.grab_frame()
polar = fp.process(frame)

print(f"Polar shape: {polar.shape}, dtype: {polar.dtype}")
print(f"Overall: min={polar.min()}, max={polar.max()}, mean={polar.mean():.1f}, std={polar.std():.1f}")
print()

# Print row-by-row stats
print("Row-by-row mean brightness (row 0=outer edge, row 63=center):")
for r in range(0, 64, 2):
    row = polar[r, :]
    bar = '#' * int(row.mean() / 5)
    print(f"  row {r:2d}: mean={row.mean():5.1f}  std={row.std():5.1f}  max={row.max():3d}  {bar}")

print()
print("Column brightness profile (mean across all rows, every 8th column):")
col_means = polar.mean(axis=0)
for c in range(0, 128, 8):
    val = col_means[c]
    bar = '#' * int(val / 5)
    print(f"  col {c:3d}: mean={val:5.1f}  {bar}")

# Save the polar image for visual inspection
cv2.imwrite("polar_debug.png", polar)
print(f"\nSaved polar_debug.png ({polar.shape[1]}x{polar.shape[0]})")

# Also save a magnified version
magnified = cv2.resize(polar, (polar.shape[1]*4, polar.shape[0]*4), interpolation=cv2.INTER_NEAREST)
cv2.imwrite("polar_debug_4x.png", magnified)
print(f"Saved polar_debug_4x.png (magnified 4x)")
