"""
Chapter 11 – Bug: 'get_vibrant_mask' is called but never defined (Page 5)

The Mask2Former code calls:

    seg_color = get_vibrant_mask(segmentation)   # Colorize the Segmentation Map

The text description says: "The function get_vibrant_mask(segmentation) colorizes
segment IDs with distinct RGB values for visual interpretability"

However, get_vibrant_mask() is never defined anywhere in the chapter.
Python raises NameError when this line executes.

FIX: Add the function definition before it is called:

    def get_vibrant_mask(segmentation):
        unique_ids = np.unique(segmentation)
        color_map  = np.zeros((*segmentation.shape, 3), dtype=np.uint8)
        for uid in unique_ids:
            np.random.seed(int(uid))                     # reproducible color per id
            color_map[segmentation == uid] = np.random.randint(0, 255, 3)
        return color_map
"""

import numpy as np

# Simulate the book code (segmentation from Mask2Former post-processing)
segmentation = np.array([[0, 0, 1, 1],
                          [0, 2, 2, 1],
                          [3, 3, 2, 1]], dtype=np.int64)

try:
    seg_color = get_vibrant_mask(segmentation)   # NameError: not defined
    print("UNEXPECTED: No error raised")
except NameError as e:
    print(f"BUG CONFIRMED (Page 5): NameError – {e}")
    print("FIX: Define get_vibrant_mask() before calling it:")
    print("  def get_vibrant_mask(segmentation):")
    print("      color_map = np.zeros((*segmentation.shape, 3), dtype=np.uint8)")
    print("      for uid in np.unique(segmentation):")
    print("          np.random.seed(int(uid))")
    print("          color_map[segmentation == uid] = np.random.randint(0, 255, 3)")
    print("      return color_map")
