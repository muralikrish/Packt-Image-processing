"""
Chapter 10 - Page 6: Watershed segmentation
Bug: rank.median() called on float image (rgb2gray returns float64 in [0,1])
but skimage.filters.rank.median() requires a uint8 image.

The book code:
    image = rgb2gray(imread('images/earth.png')[...,:3])
    denoised = rank.median(image, disk(2))

rgb2gray returns float64 in [0,1].
rank.median requires uint8 (integer dtype) input.
This raises: ValueError: ... the image dtype float64 is not supported for this function.

Fix: Convert to uint8 before calling rank.median:
    from skimage.util import img_as_ubyte
    image = img_as_ubyte(rgb2gray(imread('images/earth.png')[...,:3]))
    denoised = rank.median(image, disk(2))
"""
import numpy as np
from skimage.filters import rank
from skimage.morphology import disk

print("=" * 60)
print("rank.median on float image (Page 6)")
print("=" * 60)

# Simulate what rgb2gray returns: float64 in [0, 1]
float_image = np.random.rand(100, 100).astype(np.float64)  # dtype=float64

print(f"\nSimulated float image dtype: {float_image.dtype}, range: [{float_image.min():.3f}, {float_image.max():.3f}]")
print("\nAttempting rank.median on float image (book code)...")
try:
    denoised = rank.median(float_image, disk(2))
    print("No error raised (unexpected).")
except Exception as e:
    print(f"CONFIRMED ERROR: {type(e).__name__}: {e}")

# Correct approach: convert to uint8 first
print("\nApplying fix: convert to uint8 before rank.median...")
from skimage.util import img_as_ubyte
uint8_image = img_as_ubyte(float_image)
print(f"Converted dtype: {uint8_image.dtype}, range: [{uint8_image.min()}, {uint8_image.max()}]")
try:
    denoised = rank.median(uint8_image, disk(2))
    print(f"CONFIRMED FIX WORKS: denoised shape={denoised.shape}, dtype={denoised.dtype}")
except Exception as e:
    print(f"FIX also failed: {e}")
