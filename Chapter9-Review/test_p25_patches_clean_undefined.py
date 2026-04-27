"""
Chapter 9 - Page 25: Dictionary Learning - 'patches_clean' NameError

The code on page 25 uses `patches_clean` which is never defined in the shown
code snippets. The text says "Also obtain patches_clean from the clean image for
dictionary training (more robust than training on noisy patches)." but
the actual code to extract patches from `img_gray` is absent.

Only `patches` (from `noisy`) is defined. `patches_clean` → NameError.
"""
import numpy as np
import traceback

print("=" * 60)
print("Dictionary Learning: 'patches_clean' NameError (Page 25)")
print("=" * 60)

# Reproduce the minimal code from the book up to the point of the NameError
# (without requiring actual image files)

# Simulate img_gray (as book would have loaded)
np.random.seed(0)
h, w = 64, 64
img_gray = np.random.rand(h, w).astype(np.float32)
sigma = 0.08
rng = np.random.RandomState(0)
noisy = img_gray + rng.normal(scale=sigma, size=img_gray.shape)
noisy = np.clip(noisy, 0.0, 1.0)

patch_size = 8
stride = 3
n_atoms = 512
sparsity = 4
n_samples_for_dict = 40000
random_state = 0
p = patch_size

# This is defined (from noisy):
try:
    from skimage.util import view_as_windows
    windows = view_as_windows(noisy, (p, p), step=stride)
    n_rows, n_cols, _, _ = windows.shape
    num_patches = n_rows * n_cols
    patches = windows.reshape(num_patches, p * p)
    print(f"  patches defined:       shape={patches.shape}  ✓")
except Exception as e:
    print(f"  Could not define patches: {e}")
    patches = np.zeros((100, p * p))

# patches_clean is NOT defined anywhere in the shown code
# The book says "Also obtain patches_clean from the clean image" but shows
# NO CODE to do this. Let's confirm the NameError:
print()
print("Attempting to use `patches_clean` as in book (page 25):")
print("  n_train = min(n_samples_for_dict, num_patches)")
print("  train_idx = rng.choice(num_patches, size=n_train, replace=False)")
print("  train_patches = patches_clean[train_idx]  ← BOOK CODE")
print()

try:
    n_train = min(n_samples_for_dict, num_patches)
    train_idx = rng.choice(num_patches, size=n_train, replace=False)
    train_patches = patches_clean[train_idx]  # <-- this NameError is expected
    print("  Unexpectedly succeeded — TEST INVALID")
except NameError as e:
    print(f"  CONFIRMED NameError: {e}")
    print()
    print("  patches_clean is used but never defined in the shown code snippets.")
    print("  The text mentions it but no extraction code is provided.")
except Exception as e:
    print(f"  Unexpected error: {e}")

print()
print("DIAGNOSIS:")
print("  The book's walkthrough describes obtaining patches_clean from the clean")
print("  image (img_gray) for dictionary training. However, the code to do this")
print("  is MISSING from the printed snippets. Readers will get a NameError.")
print()
print("FIX: Add the following code after defining `patches` from noisy:")
print()
print("  # Also extract patches from the clean image for dictionary training")
print("  windows_clean = view_as_windows(img_gray, (p, p), step=stride)")
print("  patches_clean = windows_clean.reshape(num_patches, p * p)")
print()
print("  Note: patches_clean and patches must have the same num_patches")
print("  (both extracted with same stride from same-sized images).")
