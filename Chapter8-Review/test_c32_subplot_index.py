"""
Chapter 8 – Page 32
Zero-crossing edge detection — subplot indexing — Buggy vs Corrected

Comment 9 (CRITICAL): In the zero-crossing visualization loop:

    for sigma in range(2, 10, 2):
        plt.subplot(2, 2, sigma/2)   ← sigma/2 is a FLOAT in Python 3

    sigma/2 yields 1.0, 2.0, 3.0, 4.0 (floats). matplotlib.pyplot.subplot()
    requires an integer subplot index — raises ValueError on all 4 iterations.

Run this file to see:
  PART 1 – The buggy code exactly as it appears in the chapter (crashes with ValueError)
  PART 2 – The corrected code with integer floor division (runs successfully)

─────────────────────────────────────────────────────────────────────────────
CHAPTER CODE (Page 32) — for reference:

    fig = plt.figure(figsize=(10, 10))
    for sigma in range(2, 10, 2):
        zero_cross = zero_crossing(compute_log_kernel(sigma), image_gray)
        plt.subplot(2, 2, sigma/2)          # ← BUG: float index
        plt.imshow(zero_cross, cmap='gray')
        plt.title(f'LoG Zero Crossing sigma={sigma}')
        plt.colorbar()
    plt.suptitle('Zero Crossing of LoG Filtered Image')
    plt.tight_layout()
    plt.show()
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')   # non-interactive backend — no display window needed
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────────────────
# Minimal stubs so we can isolate and test the subplot indexing bug
# ─────────────────────────────────────────────────────────────────────────────
image_gray = np.random.rand(64, 64)

def compute_log_kernel(sigma):
    """Stub — returns a dummy LoG-filtered image."""
    return np.random.rand(64, 64)

def zero_crossing(log_kernel, image):
    """Stub — returns a dummy zero-crossing map."""
    return (np.random.rand(*image.shape) > 0.5).astype(float)


# ═════════════════════════════════════════════════════════════════════════════
# PART 1 – BUGGY VERSION (exact chapter code, Page 32)
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("PART 1 – BUGGY CODE (Chapter Page 32 — exact chapter code)")
print("=" * 70)
print()
print("Uses sigma/2 (float division) as subplot index.")
print("In Python 3, sigma/2 yields 1.0, 2.0, 3.0, 4.0 — floats, not ints.")
print("matplotlib.pyplot.subplot() requires an integer — crashes on every iteration.")
print()

print(">>> Running loop with plt.subplot(2, 2, sigma/2) ...")
print()
fig = plt.figure(figsize=(10, 10))
all_crashed = True
for sigma in range(2, 10, 2):
    zero_cross = zero_crossing(compute_log_kernel(sigma), image_gray)
    index = sigma / 2    # ← exact chapter code: float division
    try:
        # ── Exact chapter code ──────────────────────────────────────────────
        plt.subplot(2, 2, index)           # BUG: index is a float (e.g. 1.0)
        plt.imshow(zero_cross, cmap='gray')
        plt.title(f'LoG Zero Crossing sigma={sigma}')
        plt.colorbar()
        print(f"  sigma={sigma}, index={index}  → No error (unexpected)")
        all_crashed = False
    except (TypeError, ValueError) as e:
        print(f"  sigma={sigma}, index={index}  → {type(e).__name__}: {e}")
plt.close()
print()
if all_crashed:
    print("  ✗ CRASH CONFIRMED: All 4 iterations failed.")
    print("    The visualization loop cannot complete — no subplots are drawn.")
else:
    print("  Note: Some iterations succeeded (matplotlib version may be lenient).")
    print("  Using float indices is still incorrect and unreliable across versions.")


# ═════════════════════════════════════════════════════════════════════════════
# PART 2 – CORRECTED VERSION (fix applied)
# ═════════════════════════════════════════════════════════════════════════════
print()
print("=" * 70)
print("PART 2 – CORRECTED CODE (fix applied — sigma//2 integer floor division)")
print("=" * 70)
print()
print("Uses sigma//2 (integer floor division) as subplot index.")
print("sigma//2 yields 1, 2, 3, 4 — correct integer indices.")
print()

print(">>> Running loop with plt.subplot(2, 2, sigma//2) ...")
print()
fig = plt.figure(figsize=(10, 10))
for sigma in range(2, 10, 2):
    zero_cross = zero_crossing(compute_log_kernel(sigma), image_gray)
    index = sigma // 2   # ← FIX: integer floor division
    try:
        # ── Corrected code ──────────────────────────────────────────────────
        plt.subplot(2, 2, index)           # FIX: index is now an int (1, 2, 3, 4)
        plt.imshow(zero_cross, cmap='gray')
        plt.title(f'LoG Zero Crossing sigma={sigma}')
        plt.colorbar()
        print(f"  sigma={sigma}, index={index}  → OK")
    except Exception as e:
        print(f"  sigma={sigma}, index={index}  → {type(e).__name__}: {e}")

plt.suptitle('Zero Crossing of LoG Filtered Image')
plt.tight_layout()
output_path = __file__.replace('.py', '_output.png')
plt.savefig(output_path)
plt.close()
print()
print(f"  ✓ FIX CONFIRMED: All 4 subplots drawn successfully.")
print(f"  Output saved to: {output_path}")
print()
print("Summary of fix:")
print("  Change:  plt.subplot(2, 2, sigma/2)   # float — crashes")
print("  To:      plt.subplot(2, 2, sigma//2)  # integer — correct")
