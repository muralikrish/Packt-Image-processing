"""
Tests for Comments 26 & 27:
    scikit-image bilateral filter and non-local means:
    'multichannel' parameter was deprecated in 0.19, removed in later versions.
    Should be replaced with channel_axis=None (grayscale) or channel_axis=-1 (color).
"""
import numpy as np
import skimage
from skimage import color, io
from skimage.util import img_as_float, random_noise
from skimage.restoration import denoise_bilateral, denoise_nl_means, estimate_sigma

print("=" * 60)
print(f"scikit-image version: {skimage.__version__}")
print("=" * 60)

# Create a small synthetic noisy image for testing
im_color = img_as_float(io.imread('mac-book.png'))[..., :3]
im_gray = color.rgb2gray(im_color)
sigma = 0.1
noisy_gray = np.clip(im_gray + sigma * np.random.standard_normal(im_gray.shape), 0, 1)
noisy_color = np.clip(im_color + sigma * np.random.standard_normal(im_color.shape), 0, 1)

# ── Comment 26: bilateral filter with multichannel=False ─────────────────────
print("\n--- Comment 26: denoise_bilateral with multichannel=False ---")
try:
    result = denoise_bilateral(noisy_gray, sigma_color=0.1, sigma_spatial=5,
                               multichannel=False)
    print("PASS with multichannel=False (no deprecation error)")
except TypeError as e:
    print(f"FAIL/REMOVED: TypeError: {e}")
except Exception as e:
    print(f"Other: {type(e).__name__}: {e}")

print("\n--- Comment 26: denoise_bilateral with channel_axis=None (fix) ---")
try:
    result = denoise_bilateral(noisy_gray, sigma_color=0.1, sigma_spatial=5,
                               channel_axis=None)
    print("PASS with channel_axis=None")
except Exception as e:
    print(f"FAIL: {type(e).__name__}: {e}")

# ── Comment 27: estimate_sigma with multichannel=True ────────────────────────
print("\n--- Comment 27: estimate_sigma with multichannel=True ---")
try:
    sigma_est = np.mean(estimate_sigma(noisy_color, multichannel=True))
    print(f"PASS with multichannel=True, sigma_est={sigma_est:.4f}")
except TypeError as e:
    print(f"FAIL/REMOVED: TypeError: {e}")
except Exception as e:
    print(f"Other: {type(e).__name__}: {e}")

print("\n--- Comment 27: estimate_sigma with channel_axis=-1 (fix) ---")
try:
    sigma_est = np.mean(estimate_sigma(noisy_color, channel_axis=-1))
    print(f"PASS with channel_axis=-1, sigma_est={sigma_est:.4f}")
except Exception as e:
    print(f"FAIL: {type(e).__name__}: {e}")

# ── Comment 27: denoise_nl_means with multichannel=True ──────────────────────
print("\n--- Comment 27: denoise_nl_means with multichannel=True ---")
patch_kw = dict(patch_size=3, patch_distance=4, multichannel=True)
try:
    # Use tiny crop for speed
    tiny = noisy_color[:64, :64]
    sigma_est = np.mean(estimate_sigma(tiny, channel_axis=-1))
    result = denoise_nl_means(tiny, h=0.8 * sigma_est, fast_mode=True, **patch_kw)
    print("PASS with multichannel=True")
except TypeError as e:
    print(f"FAIL/REMOVED: TypeError: {e}")
except Exception as e:
    print(f"Other: {type(e).__name__}: {e}")

print("\n--- Comment 27: denoise_nl_means with channel_axis=-1 (fix) ---")
patch_kw_fixed = dict(patch_size=3, patch_distance=4, channel_axis=-1)
try:
    tiny = noisy_color[:64, :64]
    sigma_est = np.mean(estimate_sigma(tiny, channel_axis=-1))
    result = denoise_nl_means(tiny, h=0.8 * sigma_est, fast_mode=True, **patch_kw_fixed)
    print(f"PASS with channel_axis=-1, output shape: {result.shape}")
except Exception as e:
    print(f"FAIL: {type(e).__name__}: {e}")
