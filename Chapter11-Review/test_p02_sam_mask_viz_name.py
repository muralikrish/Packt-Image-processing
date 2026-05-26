"""
Chapter 11 – Bug: Variable name mismatch 'sam_mask_viz' vs 'sam1_mask_viz' (Pages 2-3)

On page 2 the visualization array is created as:
    sam_mask_viz = np.zeros_like(image_rgb)   # correct name

On page 3 the loop writes into a DIFFERENT (undefined) variable:
    sam1_mask_viz[m] = color                  # 'sam1_mask_viz' is not defined

Python will raise a NameError because 'sam1_mask_viz' was never assigned.

FIX: Change 'sam1_mask_viz[m] = color' → 'sam_mask_viz[m] = color'
"""

import numpy as np

# Simulate the book code
image_rgb = np.zeros((100, 100, 3), dtype=np.uint8)

# Page 2: array created as 'sam_mask_viz'
sam_mask_viz = np.zeros_like(image_rgb)

# Page 3: loop uses 'sam1_mask_viz' (undefined)
try:
    fake_masks = [{"segmentation": np.ones((100, 100), dtype=bool)}]
    sorted_masks = fake_masks
    for i, ann in enumerate(sorted_masks[:10]):
        m = ann["segmentation"]
        color = np.array([255, 0, 0], dtype=np.uint8)
        sam1_mask_viz[m] = color   # BUG: 'sam1_mask_viz' is not defined
    print("UNEXPECTED: No error raised")
except NameError as e:
    print(f"BUG CONFIRMED (Pages 2-3): NameError – {e}")
    print("FIX: Replace 'sam1_mask_viz[m] = color' with 'sam_mask_viz[m] = color'")
