"""
Chapter 9 - Page 41: plot_inpainted() - alpha channel out of range

The function on page 41 builds an RGBA overlay for visualization:

    mask = np.array(mask_image)           # PIL 'L' mode → values 0-255
    overlay = np.zeros((*mask.shape, 4))  # RGBA
    overlay[..., 0] = 1.0                 # Red channel: OK (0..1)
    overlay[..., 3] = 0.5 * mask          # BUG: alpha up to 0.5*255 = 127.5 (not in [0,1])

matplotlib expects float RGBA arrays to have all channels in [0, 1].
An alpha value of 127.5 is 127.5× the maximum, causing clipping and wrong rendering.

The fix: divide by 255 so alpha is in [0, 0.5].
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import warnings

print("=" * 60)
print("plot_inpainted(): Alpha channel out-of-range bug (Page 41)")
print("=" * 60)

# ── Simulate what the book's function does ─────────────────────────────────────
# Create a mock mask (PIL 'L' mode → 0..255)
mask_array_255 = np.zeros((100, 100), dtype=np.uint8)
mask_array_255[20:80, 20:80] = 255  # white = hole to inpaint

# Book code:
mask = mask_array_255.copy().astype(float)  # np.array(mask_image) for 'L' mode PIL
overlay_book = np.zeros((*mask.shape, 4))
overlay_book[..., 0] = 1.0                  # Red channel
overlay_book[..., 3] = 0.5 * mask           # BUG: values up to 0.5*255 = 127.5

print(f"\n  mask value range:            [{mask.min():.0f}, {mask.max():.0f}]")
print(f"  overlay_book alpha range:    [{overlay_book[...,3].min():.1f}, {overlay_book[...,3].max():.1f}]")
print(f"  Expected alpha range (RGBA): [0.0, 1.0]")
print(f"  CONFIRMED: alpha = {overlay_book[...,3].max():.1f} >> 1.0 (out of range)")

# Does matplotlib warn / clip?
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    fig, ax = plt.subplots()
    ax.imshow(np.zeros((100, 100, 3), dtype=np.uint8))  # mock base image
    ax.imshow(overlay_book)
    plt.close(fig)
    clipping_warnings = [str(warning.message) for warning in w]

if clipping_warnings:
    print(f"\n  matplotlib warnings: {clipping_warnings}")
else:
    print(f"\n  matplotlib silently clips values > 1.0 (no warning)")
    print(f"  Visual result: overlay appears fully opaque (alpha=1) everywhere in mask")
    print(f"  instead of semi-transparent (alpha=0.5) — overlay obscures the image.")

# ── Fixed version ──────────────────────────────────────────────────────────────
overlay_fixed = np.zeros((*mask.shape, 4))
overlay_fixed[..., 0] = 1.0
overlay_fixed[..., 3] = 0.5 * (mask / 255.0)   # FIX: normalize to [0, 0.5]

print(f"\n  overlay_fixed alpha range:   [{overlay_fixed[...,3].min():.3f}, {overlay_fixed[...,3].max():.3f}]  ✓")

# Compare the two visually
mock_image = np.full((100, 100, 3), 128, dtype=np.uint8)  # gray background

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(mock_image)
axes[0].imshow(overlay_book)
axes[0].set_title(f"Book code\nalpha range [0, {overlay_book[...,3].max():.0f}] (WRONG)")
axes[0].axis('off')
axes[1].imshow(mock_image)
axes[1].imshow(overlay_fixed)
axes[1].set_title(f"Fixed\nalpha range [0, 0.5] (CORRECT)")
axes[1].axis('off')
plt.suptitle("plot_inpainted() alpha channel: book vs fixed")
plt.tight_layout()
plt.savefig('Chapter9-Review/fig_p41_overlay_alpha_bug.png', dpi=100)
print("\n  Figure saved: Chapter9-Review/fig_p41_overlay_alpha_bug.png")

print()
print("CONCLUSION:")
print("  overlay[..., 3] = 0.5 * mask  where mask ∈ [0, 255]")
print("  This sets alpha to [0, 127.5], but matplotlib RGBA float needs [0, 1].")
print("  matplotlib clips values > 1.0 → overlay is opaque in all mask regions")
print("  instead of being semi-transparent (half-see-through).")
print()
print("FIX:")
print("  overlay[..., 3] = 0.5 * (mask / 255.0)  # normalize to [0, 0.5]")
print("  OR:")
print("  overlay[..., 3] = 0.5 * (mask > 128).astype(float)  # binary mask")
