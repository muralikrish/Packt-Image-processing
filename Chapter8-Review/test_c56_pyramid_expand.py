"""
Chapter 8 – Page 56
Laplacian pyramid reconstruction — pyramid_expand missing import — Buggy vs Corrected

Comment 14 (CRITICAL): The function reconstruct_from_laplacian() calls
    pyramid_expand() but the chapter only imports pyramid_gaussian and
    pyramid_laplacian. pyramid_expand is a separate function in skimage.transform
    and must be imported explicitly.
    → NameError: name 'pyramid_expand' is not defined

Run this file to see:
  PART 1 – The buggy code exactly as it appears in the chapter (crashes with NameError)
  PART 2 – The corrected code with pyramid_expand added to the import (runs successfully)

─────────────────────────────────────────────────────────────────────────────
CHAPTER CODE (Page 56) — for reference:

    # Chapter imports (incomplete — pyramid_expand missing):
    from skimage.transform import pyramid_gaussian, pyramid_laplacian

    def mmnorm(im):
        mn, mx = im.min(), im.max()
        return (im - mn) / (mx - mn + 1e-12)

    def build_laplacian_pyramid(image, max_layer, channel_axis=-1):
        gauss_pyr = list(pyramid_gaussian(image, max_layer=max_layer,
                                          channel_axis=channel_axis))
        lap_pyr = list(pyramid_laplacian(image, max_layer=max_layer,
                                          channel_axis=channel_axis))
        return lap_pyr

    def reconstruct_from_laplacian(lap_pyr, boost=1.5):
        img = mmnorm(lap_pyr[-1])
        for p in reversed(lap_pyr[:-1]):
            img = mmnorm(p) * boost + resize(pyramid_expand(mmnorm(img),   # ← BUG
                                              channel_axis=-1), p.shape)
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
from skimage.transform import resize


# ─────────────────────────────────────────────────────────────────────────────
# Shared test image — small RGB image for pyramid operations
# ─────────────────────────────────────────────────────────────────────────────
np.random.seed(42)
test_image = (np.random.rand(64, 64, 3) * 255).astype(np.uint8) / 255.0


def mmnorm(im):
    mn, mx = im.min(), im.max()
    return (im - mn) / (mx - mn + 1e-12)


# ═════════════════════════════════════════════════════════════════════════════
# PART 1 – BUGGY VERSION (exact chapter code, Page 56)
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("PART 1 – BUGGY CODE (Chapter Page 56 — exact chapter code)")
print("=" * 70)
print()
print("Chapter imports only pyramid_gaussian and pyramid_laplacian.")
print("pyramid_expand is called inside reconstruct_from_laplacian() but never imported.")
print()

# ── Exact chapter imports ────────────────────────────────────────────────────
from skimage.transform import pyramid_gaussian, pyramid_laplacian
# pyramid_expand is NOT imported — as in the chapter

def build_laplacian_pyramid(image, max_layer=3, channel_axis=-1):
    # ── Exact chapter code ──────────────────────────────────────────────────
    lap_pyr = list(pyramid_laplacian(image, max_layer=max_layer,
                                     channel_axis=channel_axis))
    return lap_pyr

def reconstruct_from_laplacian(lap_pyr, boost=1.5):
    # ── Exact chapter code ──────────────────────────────────────────────────
    # BUG (Comment 14): pyramid_expand is called here but was never imported
    img = mmnorm(lap_pyr[-1])
    for p in reversed(lap_pyr[:-1]):
        img = mmnorm(p) * boost + resize(pyramid_expand(mmnorm(img),   # ← NameError
                                          channel_axis=-1), p.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


print(">>> Building Laplacian pyramid ...")
lap_pyr = build_laplacian_pyramid(test_image, max_layer=3, channel_axis=-1)
print(f"  Pyramid built: {len(lap_pyr)} levels, shapes: {[p.shape for p in lap_pyr]}")
print()
print(">>> Calling reconstruct_from_laplacian() [will crash] ...")
print()
try:
    result = reconstruct_from_laplacian(lap_pyr, boost=1.5)
    print("  No error (unexpected)")
except NameError as e:
    print(f"  NameError: {e}")
    print()
    print("  ✗ CRASH CONFIRMED.")
    print("    pyramid_expand() is called inside reconstruct_from_laplacian()")
    print("    but it was never imported. The chapter only imports:")
    print("      from skimage.transform import pyramid_gaussian, pyramid_laplacian")
    print("    pyramid_expand is a separate function that must be imported explicitly.")
except Exception as e:
    print(f"  {type(e).__name__}: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# PART 2 – CORRECTED VERSION (fix applied)
# ═════════════════════════════════════════════════════════════════════════════
print()
print("=" * 70)
print("PART 2 – CORRECTED CODE (fix applied — pyramid_expand added to import)")
print("=" * 70)
print()
print("Adds pyramid_expand to the import from skimage.transform.")
print()

# ── Corrected import ─────────────────────────────────────────────────────────
# FIX (Comment 14): Add pyramid_expand to the import
from skimage.transform import pyramid_expand   # ← the one line fix

def reconstruct_from_laplacian_corrected(lap_pyr, boost=1.5):
    # ── Same as chapter code — only the import above was added ───────────────
    img = mmnorm(lap_pyr[-1])
    for p in reversed(lap_pyr[:-1]):
        img = mmnorm(p) * boost + resize(pyramid_expand(mmnorm(img),
                                          channel_axis=-1), p.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


print(">>> Calling reconstruct_from_laplacian_corrected() ...")
print()
try:
    result = reconstruct_from_laplacian_corrected(lap_pyr, boost=1.5)
    print(f"  ✓ Ran successfully.")
    print(f"  Reconstructed image shape : {result.shape}")
    print(f"  Reconstructed pixel range : {result.min()} – {result.max()}")
    print()
    print("  The Laplacian pyramid was reconstructed back to a full-resolution image.")
except Exception as e:
    print(f"  {type(e).__name__}: {e}")

print()
print("Summary of fix:")
print("  Change:  from skimage.transform import pyramid_gaussian, pyramid_laplacian")
print("  To:      from skimage.transform import pyramid_gaussian, pyramid_laplacian, pyramid_expand")
