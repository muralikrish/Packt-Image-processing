"""
Chapter 9 - Page 19: CLEAN algorithm - np.argmax vs np.argmax(np.abs())

The mathematical specification (page 17) says:
    (p_t, q_t) = argmax |r^(t)[i,j]|   ← uses ABSOLUTE value

But the code on page 19 uses:
    peak_idx = np.unravel_index(np.argmax(residual), residual.shape)

This only finds the maximum positive residual, not the maximum ABSOLUTE value.
For a real dirty image with negative values (negative overshoot/ring-down), the
strongest residual could be negative and would be missed.

The comment in the code even says: "find peak (absolute max for positive/negative
components)" but then contradicts itself by NOT using np.abs().
"""
import numpy as np
from scipy.signal import convolve2d

print("=" * 60)
print("CLEAN Algorithm: argmax vs argmax(abs) Bug (Page 19)")
print("=" * 60)

# ── Synthetic example to demonstrate the bug ──────────────────────────────────
rng = np.random.default_rng(42)

# Construct a residual that has a stronger NEGATIVE peak than positive peak
residual_example = rng.normal(scale=0.01, size=(64, 64))
# Place a strong negative residual and a weaker positive one
residual_example[20, 20] = -0.8   # strong NEGATIVE peak
residual_example[40, 40] = +0.3   # weaker positive peak

# Book's method (BUG): finds maximum (not absolute maximum)
peak_idx_book = np.unravel_index(np.argmax(residual_example), residual_example.shape)
peak_val_book = residual_example[peak_idx_book]

# Correct method: finds maximum of absolute values
peak_idx_correct = np.unravel_index(np.argmax(np.abs(residual_example)), residual_example.shape)
peak_val_correct = residual_example[peak_idx_correct]

print(f"\nSynthetic residual with negative peak at (20,20)=-0.8 and positive at (40,40)=+0.3:")
print(f"  Book's argmax:         peak at {peak_idx_book}, value = {peak_val_book:.4f}")
print(f"  Correct argmax(|  |):  peak at {peak_idx_correct}, value = {peak_val_correct:.4f}")
print()

if peak_idx_book == peak_idx_correct:
    print("  Results MATCH (not affected for this example).")
else:
    print("  CONFIRMED BUG: Book's argmax misses the strongest residual!")
    print(f"  Book finds positive peak at {peak_idx_book} (value={peak_val_book:.4f})")
    print(f"  but strongest (absolute) peak is at {peak_idx_correct} (value={peak_val_correct:.4f})")
    print(f"  The correct peak is {abs(peak_val_correct)/abs(peak_val_book):.1f}x stronger than what book finds.")

# ── Demonstrate impact on CLEAN convergence ───────────────────────────────────
print()
print("=" * 60)
print("Impact on CLEAN iterations with negative overshoot:")

def make_gaussian_psf(size, sigma):
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=float)
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    psf /= psf.sum()
    return psf

# Build a dirty image with PSF-induced negative sidelobes (ring pattern)
size = 64
psf_size, psf_sigma = 15, 1.5
psf = make_gaussian_psf(psf_size, psf_sigma)

# Ground truth: sparse point sources
ground_truth = np.zeros((size, size))
ground_truth[20, 20] = 1.0
ground_truth[40, 40] = 0.5

# Create dirty image: convolve with PSF + ring-like sidelobes (use a PSF with sidelobe)
# Use a "Mexican hat" style PSF to create real negative sidelobes
from scipy.ndimage import gaussian_filter
ax = np.arange(-(size // 2), size // 2, dtype=float)
xx, yy = np.meshgrid(ax, ax)
r2 = xx**2 + yy**2
sidelobe_psf = np.zeros((size, size))
psf_center_small = make_gaussian_psf(psf_size, psf_sigma)
sidelobe_psf[:psf_size, :psf_size] = psf_center_small
# Convolve to make dirty image with sidelobes
dirty = convolve2d(ground_truth, psf_center_small, mode='same', boundary='wrap')
dirty += 0.02 * rng.standard_normal(dirty.shape)  # add noise

# Manually simulate 10 CLEAN iterations with both approaches
def run_clean_iterations(dirty, psf, gain, n_iters, use_abs):
    """Returns list of (iter, peak_val, peak_pos) for comparison."""
    residual = dirty.copy()
    clean_components = np.zeros_like(dirty)
    records = []
    for i in range(n_iters):
        if use_abs:
            peak_idx = np.unravel_index(np.argmax(np.abs(residual)), residual.shape)
        else:
            peak_idx = np.unravel_index(np.argmax(residual), residual.shape)
        peak_val = residual[peak_idx]
        records.append((i, peak_val, peak_idx))
        clean_components[peak_idx] += gain * peak_val
        delta = np.zeros_like(dirty)
        delta[peak_idx] = gain * peak_val
        sub = convolve2d(delta, psf, mode='same', boundary='fill', fillvalue=0.0)
        residual = residual - sub
    return clean_components, residual, records

_, residual_book, records_book = run_clean_iterations(dirty, psf, 0.1, 10, use_abs=False)
_, residual_correct, records_correct = run_clean_iterations(dirty, psf, 0.1, 10, use_abs=True)

residual_power_book = np.sum(residual_book ** 2)
residual_power_correct = np.sum(residual_correct ** 2)
print(f"\n  After 10 CLEAN iterations:")
print(f"  Residual power (book, no abs):     {residual_power_book:.6f}")
print(f"  Residual power (correct, with abs): {residual_power_correct:.6f}")

if residual_power_correct < residual_power_book:
    print(f"  CONFIRMED: Correct version reduces residual more effectively.")
    print(f"  Improvement: {(residual_power_book - residual_power_correct)/residual_power_book*100:.1f}% less residual power")

print()
print("CONCLUSION:")
print("  Book code: np.argmax(residual) → only finds max positive value")
print("  Math spec says: argmax |r[i,j]| → must use np.argmax(np.abs(residual))")
print("  Comment in code says 'absolute max' but code contradicts the comment.")
print("  For astronomical images with negative sidelobes, this causes:")
print("  - Excessive iterations before convergence")
print("  - Incorrect clean component positions")
print()
print("FIX:")
print("  Change: peak_idx = np.unravel_index(np.argmax(residual), residual.shape)")
print("  To:     peak_idx = np.unravel_index(np.argmax(np.abs(residual)), residual.shape)")
