"""
Chapter 10 - Page 50: DPT segmentation overlay – shape mismatch + seg_color undefined
Two bugs:

Bug 1: seg_color referenced in the comment but is NEVER computed in the shown code.
    # Plot image_np, seg_color and overlay side-by-side here
    → 'seg_color' is not defined anywhere in the snippet.

Bug 2: overlay computation adds a 3D image array to a 2D label map:
    seg_map = prediction.argmax(1).squeeze().cpu().numpy()   → shape (H, W), integer labels
    overlay = (np.array(image) * 0.5 + seg_map * 0.5).astype(np.uint8)
    np.array(image) has shape (H, W, 3); seg_map has shape (H, W)
    These shapes are NOT broadcast-compatible: (H,W,3) + (H,W) fails.

Fix:
    1. Colorize seg_map first using a color palette:
       palette = np.random.randint(0, 255, (num_classes, 3), dtype=np.uint8)
       seg_color = palette[seg_map]       → now shape (H, W, 3)
    2. Then blend:
       overlay = (np.array(image) * 0.5 + seg_color * 0.5).astype(np.uint8)
"""
import numpy as np

print("=" * 60)
print("DPT overlay: shape mismatch and seg_color undefined (Page 50)")
print("=" * 60)

# Simulate the problem
H, W = 480, 640
image_array = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)   # (H, W, 3)
seg_map = np.random.randint(0, 150, (H, W), dtype=np.int64)           # (H, W) integer labels

print(f"\nimage array shape: {image_array.shape}")
print(f"seg_map shape:     {seg_map.shape}")

print("\nAttempting book's overlay (3D image + 2D label map)...")
try:
    overlay = (image_array * 0.5 + seg_map * 0.5).astype(np.uint8)
    print(f"No error - output shape: {overlay.shape}")
    print("WARNING: no error raised but values are meaningless class-index colors!")
except ValueError as e:
    print(f"CONFIRMED ValueError: {e}")

# Note: numpy actually DOES raise a ValueError for shape mismatch in this case
# Let's verify what actually happens:
print("\nVerifying numpy behavior more carefully...")
a = np.ones((4, 5, 3), dtype=np.float32)
b = np.ones((4, 5), dtype=np.float32)
try:
    c = a + b
    print(f"(4,5,3) + (4,5) = shape {c.shape} - numpy DID broadcast (unexpected!)")
    print("The issue is SEMANTIC: seg_map contains integer class IDs [0..149],")
    print("NOT RGB values. Adding class IDs to pixel values produces nonsensical colors.")
    print(f"seg_map range: [{seg_map.min()}..{seg_map.max()}] → completely wrong for overlay")
except ValueError as e:
    print(f"CONFIRMED ValueError: {e}")

# Check the actual semantic bug regardless of numpy behavior
print("\nDemonstrating the semantic problem:")
print(f"seg_map values (class indices): {np.unique(seg_map)[:10]} ...")
print(f"These are NOT RGB values! Blending class-index 87 with pixel value 200 is meaningless.")
print(f"With 150 classes, seg_map values up to 149 are added to pixel values [0..255].")

# Fix: colorize seg_map first
print("\nApplying fix: colorize seg_map before blending...")
num_classes = 150
palette = np.random.randint(0, 255, (num_classes, 3), dtype=np.uint8)
seg_color = palette[seg_map]    # shape (H, W, 3) — proper RGB coloring
print(f"seg_color shape: {seg_color.shape}")
overlay_fixed = (image_array * 0.5 + seg_color * 0.5).astype(np.uint8)
print(f"CONFIRMED FIX WORKS: overlay shape={overlay_fixed.shape}, dtype={overlay_fixed.dtype}")
print(f"overlay range: [{overlay_fixed.min()}..{overlay_fixed.max()}] (valid uint8 RGB)")
