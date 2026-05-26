"""
Chapter 11 – Bug: 'crop_path' used but never defined (Page 3, LLaVA integration)

The SAM code creates the segmented crop as a NumPy array on page 3:

    mask = top_mask.astype(np.uint8)          # Extract Object Crop
    object_crop = image_rgb * mask[..., None]

But the very next snippet opens a file using 'crop_path' which is never assigned:

    with open(crop_path, "rb") as f:           # NameError: 'crop_path' not defined
        img_base64 = base64.b64encode(f.read()).decode("utf-8")

'crop_path' is a file path (string) referencing a saved image file, but the code
never saves 'object_crop' to disk nor assigns 'crop_path'.

FIX: Save the crop to disk before encoding it, then open the saved file:

    import cv2, os
    crop_path = "object_crop.jpg"
    cv2.imwrite(crop_path, cv2.cvtColor(object_crop, cv2.COLOR_RGB2BGR))
    with open(crop_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode("utf-8")
"""

import numpy as np
import base64

# Simulate the book code
image_rgb = np.zeros((100, 100, 3), dtype=np.uint8)
top_mask = np.ones((100, 100), dtype=bool)

mask = top_mask.astype(np.uint8)                # page 3: create NumPy crop
object_crop = image_rgb * mask[..., None]

# Book code immediately tries to open a file path that was never assigned
try:
    with open(crop_path, "rb") as f:            # NameError: 'crop_path' not defined
        img_base64 = base64.b64encode(f.read()).decode("utf-8")
    print("UNEXPECTED: No error raised")
except NameError as e:
    print(f"BUG CONFIRMED (Page 3): NameError – {e}")
    print("FIX: Save the NumPy array to disk first:")
    print("  import cv2")
    print("  crop_path = 'object_crop.jpg'")
    print("  cv2.imwrite(crop_path, cv2.cvtColor(object_crop, cv2.COLOR_RGB2BGR))")
