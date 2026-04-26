"""
Test for Comment 23:
    PIL ImageFilter.Kernel() with float kernel values (box blur = 1/(n*n))
    — does Pillow accept floats, or does it require integers?
"""
from PIL import Image, ImageFilter
import numpy as np

im = Image.open('mac-book.png').convert('L')

print("=" * 60)
print("Comment 23 — ImageFilter.Kernel() with float kernel")
print("=" * 60)

for n in [3, 5]:
    box_blur_kernel = np.reshape(np.ones(n * n), (n, n)) / (n * n)
    print(f"\nKernel size: {n}x{n}, kernel dtype: {box_blur_kernel.dtype}")
    print(f"Sample kernel values: {box_blur_kernel.flatten()[:3]} ...")

    try:
        im_smoothed = im.filter(
            ImageFilter.Kernel((n, n), box_blur_kernel.flatten())
        )
        print(f"PASS: ImageFilter.Kernel accepted float32 kernel (size={n})")
    except Exception as e:
        print(f"FAIL: {type(e).__name__}: {e}")

    # Also test with explicit integer scale parameter (documented usage)
    try:
        scale = n * n
        kernel_int = np.ones(n * n, dtype=np.int32)
        im_smoothed2 = im.filter(
            ImageFilter.Kernel((n, n), kernel_int, scale=scale)
        )
        print(f"PASS: ImageFilter.Kernel with int kernel + scale={scale}")
    except Exception as e:
        print(f"FAIL int+scale: {type(e).__name__}: {e}")

print("\nPillow version:", Image.__version__)
