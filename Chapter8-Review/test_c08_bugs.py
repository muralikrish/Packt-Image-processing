"""
Chapter 8 – Image Enhancements using Derivatives
Technical Review: Code verification and bug testing
"""

import numpy as np
import traceback
import sys

print("=" * 70)
print("Chapter 8 – Code Bug Verification Tests")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────
# TEST 1 (Page 2-3): arctan vs arctan2 in compute_grads()
# ─────────────────────────────────────────────────────────────────────
print("\n[TEST 1] Page 2-3: compute_grads() – arctan vs arctan2")
print("-" * 60)

eps = 1e-6

def compute_grads_original(im):
    """Author's version – uses np.arctan"""
    from scipy import signal
    ker_x = np.array([[-1, 1]])
    ker_y = np.array([[-1], [1]])
    im_x = np.clip(signal.convolve2d(im, ker_x, mode='same'), 0, 1)
    im_y = np.clip(signal.convolve2d(im, ker_y, mode='same'), 0, 1)
    im_mag = np.sqrt(im_x**2 + im_y**2)
    im_dir = np.arctan(im_y / (im_x + eps))   # <-- AUTHOR's code
    return im_x, im_y, im_mag, im_dir

def compute_grads_corrected(im):
    """Corrected version – uses np.arctan2"""
    from scipy import signal
    ker_x = np.array([[-1, 1]])
    ker_y = np.array([[-1], [1]])
    im_x = np.clip(signal.convolve2d(im, ker_x, mode='same'), 0, 1)
    im_y = np.clip(signal.convolve2d(im, ker_y, mode='same'), 0, 1)
    im_mag = np.sqrt(im_x**2 + im_y**2)
    im_dir = np.arctan2(im_y, im_x + eps)     # <-- corrected
    return im_x, im_y, im_mag, im_dir

# Build a simple 4x4 test image with a known gradient
test_im = np.array([
    [0, 0, 1, 1],
    [0, 0, 1, 1],
    [1, 1, 0, 0],
    [1, 1, 0, 0],
], dtype=float)

_, _, _, dir_orig = compute_grads_original(test_im)
_, _, _, dir_corr = compute_grads_corrected(test_im)

arctan_range  = (dir_orig.min(), dir_orig.max())
arctan2_range = (dir_corr.min(), dir_corr.max())

print(f"  arctan  range : {arctan_range[0]:.4f} to {arctan_range[1]:.4f}  (max |range| = π/2 = {np.pi/2:.4f})")
print(f"  arctan2 range : {arctan2_range[0]:.4f} to {arctan2_range[1]:.4f}  (full -π to π)")
print()
print("  ISSUE: np.arctan() returns angles only in (-π/2, π/2).")
print("         Gradients pointing into the 2nd/3rd quadrant lose their true direction.")
print("         np.arctan2(im_y, im_x) is the correct call for full-quadrant direction.")
print("  FIX:   Replace   np.arctan(im_y / (im_x + eps))")
print("         with      np.arctan2(im_y, im_x + eps)")


# ─────────────────────────────────────────────────────────────────────
# TEST 2 (Page 32): zero_crossing subplot index – float vs int
# ─────────────────────────────────────────────────────────────────────
print("\n[TEST 2] Page 32: plt.subplot() receives float index (sigma/2)")
print("-" * 60)

import matplotlib
matplotlib.use('Agg')   # non-interactive backend for testing
import matplotlib.pyplot as plt

errors_found = []
for sigma in range(2, 10, 2):
    subplot_index = sigma / 2    # ← author writes this
    try:
        fig = plt.figure()
        plt.subplot(2, 2, subplot_index)
        plt.close(fig)
    except Exception as e:
        errors_found.append((sigma, subplot_index, str(e)))

if errors_found:
    for sigma, idx, err in errors_found:
        print(f"  sigma={sigma}: subplot(2,2,{idx}) → ERROR: {err}")
    print()
    print("  ISSUE: In Python 3, sigma/2 produces a float (1.0, 2.0, …).")
    print("         matplotlib.pyplot.subplot() requires an integer subplot index.")
    print("  FIX:   Replace sigma/2  with  sigma//2  (integer floor division).")
else:
    print("  No error raised – current matplotlib version is lenient about float indices.")
    print("  ISSUE still exists: sigma/2 produces float (1.0, 2.0, …), which is")
    print("         not guaranteed to work across all matplotlib versions.")
    print("  FIX:   Replace sigma/2  with  sigma//2  (integer floor division).")


# ─────────────────────────────────────────────────────────────────────
# TEST 3 (Page 24): apply_gradient_percentile() – undefined edge_map
# ─────────────────────────────────────────────────────────────────────
print("\n[TEST 3] Page 24: apply_gradient_percentile() – 'edge_map' undefined")
print("-" * 60)

try:
    from skimage.filters.rank import gradient_percentile
    from skimage.morphology import disk
    from skimage.color import rgb2gray
    from PIL import Image as PILImage

    def apply_gradient_percentile_original(image, radius, percentile_low, percentile_high):
        """Author's code – edge_map is never defined"""
        image_np = np.array(image.convert("RGB"))
        image_gray = rgb2gray(image_np)
        # edge_map is NEVER declared – the next line will raise NameError
        gradient_percentile(image_gray, footprint=disk(radius),
                            out=edge_map,           # <-- BUG: edge_map undefined
                            p0=percentile_low, p1=percentile_high)
        edge_rgb = np.stack([edge_map]*3, axis=-1)
        return PILImage.fromarray((255 * edge_rgb).astype('uint8'))

    # Create a small test PIL image
    test_pil = PILImage.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))
    apply_gradient_percentile_original(test_pil, radius=3,
                                       percentile_low=0.1, percentile_high=0.9)
    print("  No error raised (unexpected).")

except NameError as e:
    print(f"  NameError confirmed: {e}")
    print()
    print("  ISSUE: Variable 'edge_map' is used as output buffer in gradient_percentile()")
    print("         but is never declared/allocated before use.")
    print("  FIX:   Add before the gradient_percentile() call:")
    print("           image_uint8 = (image_gray * 255).astype(np.uint8)")
    print("           edge_map = np.zeros_like(image_uint8)")
    print("         and pass image_uint8 (not image_gray) as the first argument,")
    print("         since gradient_percentile expects a uint8 image.")

except Exception as e:
    print(f"  Other error: {type(e).__name__}: {e}")


# ─────────────────────────────────────────────────────────────────────
# TEST 4 (Page 24): gradient_percentile requires uint8 input
# ─────────────────────────────────────────────────────────────────────
print("\n[TEST 4] Page 24: gradient_percentile() – float image input")
print("-" * 60)

try:
    from skimage.filters.rank import gradient_percentile
    from skimage.morphology import disk

    float_image = np.random.rand(32, 32).astype(np.float64)  # float [0,1]
    out = np.zeros((32, 32), dtype=np.uint8)
    gradient_percentile(float_image, footprint=disk(3),
                        out=out, p0=0.1, p1=0.9)
    print("  No error raised – skimage accepted float input (version-dependent).")
    print("  NOTE: skimage rank filters are documented to require uint8 or uint16.")
    print("  RECOMMENDED FIX: Convert to uint8 before calling:")
    print("    image_uint8 = (image_gray * 255).astype(np.uint8)")

except Exception as e:
    print(f"  Error when passing float to gradient_percentile: {type(e).__name__}: {e}")
    print()
    print("  ISSUE: gradient_percentile() requires a uint8 (or uint16) image.")
    print("         The author passes image_gray which is float [0, 1].")
    print("  FIX:   Convert first: image_uint8 = (image_gray * 255).astype(np.uint8)")
    print("         then pass image_uint8 to gradient_percentile().")


# ─────────────────────────────────────────────────────────────────────
# TEST 5 (Page 56): Missing pyramid_expand import
# ─────────────────────────────────────────────────────────────────────
print("\n[TEST 5] Page 56: reconstruct_from_laplacian() – pyramid_expand import")
print("-" * 60)

try:
    # Simulate what the author imports (only pyramid_gaussian and pyramid_laplacian)
    from skimage.transform import pyramid_gaussian, pyramid_laplacian
    # pyramid_expand is NOT imported – does a call to it fail?
    pyramid_expand(np.zeros((4, 4)))
    print("  pyramid_expand resolved without import – unexpected.")
except NameError as e:
    print(f"  NameError confirmed: {e}")
    print()
    print("  ISSUE: reconstruct_from_laplacian() calls pyramid_expand() but the chapter")
    print("         only shows imports for pyramid_gaussian and pyramid_laplacian.")
    print("         pyramid_expand is a separate function and must be imported explicitly.")
    print("  FIX:   Add to imports:")
    print("           from skimage.transform import pyramid_gaussian, pyramid_laplacian, pyramid_expand")
except Exception as e:
    print(f"  Other error: {type(e).__name__}: {e}")


# ─────────────────────────────────────────────────────────────────────
# TEST 6 (Page 13): Entropy optimization – bounds restrict search to γ<1 only
# ─────────────────────────────────────────────────────────────────────
print("\n[TEST 6] Page 13: Entropy optimization – bounds=(0.1, 0.75) too restrictive")
print("-" * 60)

from scipy.optimize import minimize_scalar

def compute_entropy_test(image):
    hist, _ = np.histogram(image, bins=256, range=(0, 1), density=True)
    hist += 1e-12
    return -np.sum(hist * np.log2(hist))

def enhance_with_gamma_test(image, gamma):
    return np.power(np.clip(image, 0, 1), gamma)

# Simulate a high-contrast image (gamma > 1 might actually reduce entropy more)
bright_image = np.random.rand(64, 64) ** 0.3  # skewed bright image → γ > 1 may be optimal

def objective(gamma):
    return -compute_entropy_test(enhance_with_gamma_test(bright_image, gamma))

res_narrow = minimize_scalar(objective, bounds=(0.1, 0.75), method='bounded')
res_wide   = minimize_scalar(objective, bounds=(0.1, 5.0),  method='bounded')

print(f"  Optimal gamma with bounds (0.1, 0.75): {res_narrow.x:.4f}")
print(f"  Optimal gamma with bounds (0.1, 5.0):  {res_wide.x:.4f}")
if abs(res_wide.x - res_narrow.x) > 0.05:
    print()
    print("  ISSUE: The author hardcodes bounds=(0.1, 0.75), restricting gamma to only")
    print("         brightening transformations (γ < 1). For images that are already bright")
    print("         or need darkening (γ > 1), the optimal gamma may lie outside this range.")
    print("         The introductory text states γ can be < 1 or > 1, which contradicts the")
    print("         narrow bound. A wider range like (0.1, 3.0) is more general.")
    print("  FIX:   Change bounds=(0.1, 0.75) to bounds=(0.1, 3.0)")
else:
    print("  Optimal gamma is within the narrow bounds for this test image (context-dependent).")
    print("  NOTE:  The bound (0.1, 0.75) restricts to γ < 1 only (brightening). The chapter")
    print("         states γ can be > 1 too. Consider widening to (0.1, 3.0).")


# ─────────────────────────────────────────────────────────────────────
# TEST 7: Verify corrected gradient_percentile usage
# ─────────────────────────────────────────────────────────────────────
print("\n[TEST 7] Page 24: Corrected gradient_percentile usage (verification)")
print("-" * 60)
try:
    from skimage.filters.rank import gradient_percentile
    from skimage.morphology import disk
    from skimage.color import rgb2gray

    test_np = (np.random.rand(32, 32, 3) * 255).astype(np.uint8)
    image_gray = rgb2gray(test_np)
    image_uint8 = (image_gray * 255).astype(np.uint8)   # correct conversion
    edge_map = np.zeros_like(image_uint8)               # allocate output buffer
    gradient_percentile(image_uint8, footprint=disk(3),
                        out=edge_map, p0=0.1, p1=0.9)
    edge_rgb = np.stack([edge_map] * 3, axis=-1)
    print("  Corrected usage runs successfully.")
    print(f"  edge_map dtype={edge_map.dtype}, shape={edge_map.shape}, max={edge_map.max()}")
except Exception as e:
    print(f"  Error: {type(e).__name__}: {e}")


print("\n" + "=" * 70)
print("All tests completed.")
print("=" * 70)
