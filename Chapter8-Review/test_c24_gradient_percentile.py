"""
Chapter 8 – Page 24
apply_gradient_percentile() — Buggy vs Corrected

Comment 7: 'edge_map' is used but never declared → NameError crash
Comment 8: float64 image passed to gradient_percentile (requires uint8) → precision loss

Run this file to see:
  PART 1 – The buggy code exactly as it appears in the chapter (crashes with NameError)
  PART 2 – The corrected code with the fix applied (runs successfully and saves output)

─────────────────────────────────────────────────────────────────────────────
CHAPTER CODE (Page 24) — for reference:

    def apply_gradient_percentile(image: Image, radius: int,
                                  percentile_low: int, percentile_high: int):
        if percentile_low > percentile_high:
            raise ValueError("Lower percentile must be <= higher percentile")
        # Convert PIL to grayscale float
        image_np = np.array(image.convert("RGB"))
        image_gray = rgb2gray(image_np)

        # Compute gradient percentile
        gradient_percentile(image_gray, footprint=disk(radius),
                         out=edge_map, p0=percentile_low, p1=percentile_high)

        # Convert to RGB for Gradio
        edge_rgb = np.stack([edge_map]*3, axis=-1)
        return Image.fromarray((255*edge_rgb).astype('uint8'))

    interface = gr.Interface(
        fn=apply_gradient_percentile,
        inputs=[
            gr.Image(type="pil", label="Upload Image"),
            gr.Slider(1, 10, step=1, value=3, label="Neighborhood Radius"),
            gr.Slider(0.1, 1, step=0.1, value=0.1, label="Percentile Low"),
            gr.Slider(0, 1, step=0.1, value=1, label="Percentile High")
        ],
        outputs=gr.Image(type="pil", label="Edge Map (Gradient Percentile)"),
        title="Edge Detection using skimage.filters.rank.gradient_percentile",
        description="Upload an image and adjust the radius and percentile to
            visualize edge maps using percentile-based gradient detection."
    )
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
from skimage.filters.rank import gradient_percentile
from skimage.morphology import disk
from skimage.color import rgb2gray
from PIL import Image
import os

# ─────────────────────────────────────────────────────────────────────────────
# Shared test image – a 128x128 synthetic image with clear edges
# ─────────────────────────────────────────────────────────────────────────────
def make_test_image():
    """Create a simple test image with visible edges (checkerboard pattern)."""
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[0:64, 0:64] = [200, 200, 200]   # light top-left
    img[0:64, 64:]  = [50,  50,  50]    # dark top-right
    img[64:, 0:64]  = [50,  50,  50]    # dark bottom-left
    img[64:, 64:]   = [200, 200, 200]   # light bottom-right
    return Image.fromarray(img)


# ═════════════════════════════════════════════════════════════════════════════
# PART 1 – BUGGY VERSION (exact chapter code, Page 24)
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("PART 1 – BUGGY CODE (Chapter Page 24 — exact chapter code)")
print("=" * 70)
print()
print("This is the exact function from the chapter.")
print("It will raise a NameError because 'edge_map' is never declared.")
print()

def apply_gradient_percentile(image: Image, radius: int,
                              percentile_low: int, percentile_high: int):
    # ── Exact chapter code ──────────────────────────────────────────────────
    if percentile_low > percentile_high:
        raise ValueError("Lower percentile must be <= higher percentile")
    # Convert PIL to grayscale float
    image_np = np.array(image.convert("RGB"))
    image_gray = rgb2gray(image_np)

    # Compute gradient percentile
    # BUG 1 (Comment 7): edge_map is never declared → NameError
    # BUG 2 (Comment 8): image_gray is float64; gradient_percentile needs uint8
    gradient_percentile(image_gray, footprint=disk(radius),
                     out=edge_map, p0=percentile_low, p1=percentile_high)

    # Convert to RGB for Gradio
    edge_rgb = np.stack([edge_map]*3, axis=-1)
    return Image.fromarray((255*edge_rgb).astype('uint8'))


test_image = make_test_image()

print(">>> Calling apply_gradient_percentile() [chapter code] ...")
print()
try:
    result = apply_gradient_percentile(test_image, radius=3,
                                       percentile_low=0.1,
                                       percentile_high=0.9)
    print("  (No error — unexpected)")

except NameError as e:
    print(f"  NameError: {e}")
    print()
    print("  ✗ CRASH CONFIRMED.")
    print("    'edge_map' is used on line:")
    print("        gradient_percentile(..., out=edge_map, ...)")
    print("    but it was never declared or allocated before that call.")

except Exception as e:
    print(f"  {type(e).__name__}: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# PART 2 – CORRECTED VERSION (with both bugs fixed)
# ═════════════════════════════════════════════════════════════════════════════
print()
print("=" * 70)
print("PART 2 – CORRECTED CODE (both bugs fixed)")
print("=" * 70)
print()
print("Fix 1 (Comment 7): Allocate edge_map before passing it as output buffer.")
print("Fix 2 (Comment 8): Convert float image to uint8 before calling gradient_percentile.")
print()

def apply_gradient_percentile_corrected(image: Image, radius: int,
                                        percentile_low: int, percentile_high: int):
    # ── Same structure as the chapter code, with two lines added ────────────
    if percentile_low > percentile_high:
        raise ValueError("Lower percentile must be <= higher percentile")
    # Convert PIL to grayscale float
    image_np = np.array(image.convert("RGB"))
    image_gray = rgb2gray(image_np)

    # Fix 2 (Comment 8): Convert float image to uint8 before calling gradient_percentile
    image_uint8 = (image_gray * 255).astype(np.uint8)

    # Fix 1 (Comment 7): Allocate the output buffer before passing it as 'out'
    edge_map = np.zeros_like(image_uint8)

    # Compute gradient percentile
    gradient_percentile(image_uint8, footprint=disk(radius),
                     out=edge_map, p0=percentile_low, p1=percentile_high)

    # Convert to RGB for Gradio
    edge_rgb = np.stack([edge_map]*3, axis=-1)
    return Image.fromarray(edge_rgb)


print(">>> Calling apply_gradient_percentile_corrected() ...")
print()
try:
    result = apply_gradient_percentile_corrected(test_image, radius=3,
                                                 percentile_low=0.1,
                                                 percentile_high=0.9)
    # Save the output image so you can inspect it
    output_dir  = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(output_dir, "c24_gradient_percentile_output.png")
    result.save(output_path)

    arr = np.array(result)
    print(f"  ✓ Ran successfully.")
    print(f"  Output image shape : {arr.shape}")
    print(f"  Output pixel range : {arr.min()} – {arr.max()}")
    print(f"  Saved to           : {output_path}")
    print()
    print("  The output image highlights edges in the test image.")
    print("  Strong edges (large gradient) appear bright (high pixel values).")
    print("  Flat regions with little change appear dark (near 0).")

except Exception as e:
    print(f"  {type(e).__name__}: {e}")

print()
print("=" * 70)
print("Summary of fixes applied:")
print("  Comment 7 – Added:  edge_map = np.zeros_like(image_uint8)")
print("  Comment 8 – Added:  image_uint8 = (image_gray * 255).astype(np.uint8)")
print("               and passed image_uint8 (not image_gray) to gradient_percentile()")
print("=" * 70)
