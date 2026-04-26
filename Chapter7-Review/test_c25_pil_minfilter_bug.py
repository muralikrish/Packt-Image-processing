"""
Test for Comment 25:
    In the Max/Min filter code, 'im1' is used instead of 'im'.
    This should raise a NameError.
"""
from PIL import Image, ImageFilter
import numpy as np

im = Image.open('mac-book.png').convert('L')
# Add salt-and-pepper noise
im_arr = np.array(im)
noise = np.random.random(im_arr.shape)
im_arr[noise > 0.9] = 255
im_arr[noise < 0.1] = 0
im = Image.fromarray(im_arr)

sz = 3

print("=" * 60)
print("Comment 25 — im1 NameError in Min filter code")
print("=" * 60)

# TEST 1: Chapter code as-is — uses im1 (undefined)
print("\n--- TEST 1: Chapter code (uses undefined 'im1') ---")
try:
    im_max_out = im.filter(ImageFilter.MaxFilter(size=sz))
    im_min_out = im1.filter(ImageFilter.MinFilter(size=sz))   # noqa: F821 — intentional bug
    print("PASS (unexpected — im1 should not exist)")
except NameError as e:
    print(f"CONFIRMED BUG — NameError: {e}")
except Exception as e:
    print(f"Other error: {type(e).__name__}: {e}")

# TEST 2: Fixed code — uses im
print("\n--- TEST 2: Fixed code (uses 'im') ---")
try:
    im_max_out = im.filter(ImageFilter.MaxFilter(size=sz))
    im_min_out = im.filter(ImageFilter.MinFilter(size=sz))
    print(f"PASS: MaxFilter output size: {im_max_out.size}, MinFilter output size: {im_min_out.size}")
except Exception as e:
    print(f"FAIL: {type(e).__name__}: {e}")
