import numpy as np
from skimage.color import rgb2gray
from skimage.io import imread

# ── Exact chapter code ──────────────────────────────────────────────────────

def find_closest_palette_color(old_pixel, num_colors=2):
    step = 255 / (num_colors - 1)
    return np.round(old_pixel / step) * step

def get_dithered_image(image, num_colors):
    dithered = np.copy(image)
    h, w = dithered.shape
    for x in range(h):
        for y in range(w):
            old_pixel = dithered[x, y]
            new_pixel = find_closest_palette_color(old_pixel, num_colors)
            dithered[x, y] = new_pixel
            quant_error = old_pixel - new_pixel
            if y + 1 < w:
                dithered[x, y + 1] += quant_error * 7 / 16
            if x + 1 < h and y > 0:
                dithered[x + 1, y - 1] += quant_error * 3 / 16
            if x + 1 < h:
                dithered[x + 1, y] += quant_error * 5 / 16
            if x + 1 < h and y + 1 < w:
                dithered[x + 1, y + 1] += quant_error * 1 / 16

    # Final quantization (chapter code — clip AFTER)
    dithered = find_closest_palette_color(dithered, num_colors)
    dithered = np.clip(dithered, 0, 255).astype(np.uint8)
    return dithered

# ── Fixed version: clip BEFORE final quantization ───────────────────────────

def get_dithered_image_fixed(image, num_colors):
    dithered = np.copy(image)
    h, w = dithered.shape
    for x in range(h):
        for y in range(w):
            old_pixel = dithered[x, y]
            new_pixel = find_closest_palette_color(old_pixel, num_colors)
            dithered[x, y] = new_pixel
            quant_error = old_pixel - new_pixel
            if y + 1 < w:
                dithered[x, y + 1] += quant_error * 7 / 16
            if x + 1 < h and y > 0:
                dithered[x + 1, y - 1] += quant_error * 3 / 16
            if x + 1 < h:
                dithered[x + 1, y] += quant_error * 5 / 16
            if x + 1 < h and y + 1 < w:
                dithered[x + 1, y + 1] += quant_error * 1 / 16

    # Fixed: clip BEFORE final quantization
    dithered = np.clip(dithered, 0, 255)
    dithered = find_closest_palette_color(dithered, num_colors)
    dithered = np.clip(dithered, 0, 255).astype(np.uint8)
    return dithered

# ── Demonstrate the bug ──────────────────────────────────────────────────────

print("=" * 60)
print("STEP 1: Show what find_closest_palette_color does on out-of-range values")
print("=" * 60)
num_colors = 2
step = 255 / (num_colors - 1)  # step = 255.0

# Simulate a pixel that drifted out of [0,255] due to error diffusion
out_of_range_values = np.array([-30.0, -10.0, 0.0, 127.5, 255.0, 270.0, 300.0])
quantized_before_clip = find_closest_palette_color(out_of_range_values, num_colors)
clipped_first          = find_closest_palette_color(np.clip(out_of_range_values, 0, 255), num_colors)

print(f"\n{'Input':>10} | {'Quantize then clip':>20} | {'Clip then quantize':>20} | {'Different?':>10}")
print("-" * 70)
for val, q, c in zip(out_of_range_values, quantized_before_clip, clipped_first):
    final_chapter = np.clip(q, 0, 255)   # what chapter does: clip after
    different = "*** BUG ***" if final_chapter != c else "same"
    print(f"{val:>10.1f} | {final_chapter:>20.1f} | {c:>20.1f} | {different:>10}")

print("\n" + "=" * 60)
print("STEP 2: Run both versions on a small synthetic image and compare unique palette values")
print("=" * 60)

# Small 8x8 float image with deliberate edge-pushing values
np.random.seed(42)
test_image = np.random.uniform(0, 255, (8, 8)).astype(np.float32)

for k in [2, 4]:
    result_chapter = get_dithered_image(test_image.copy(), k)
    result_fixed   = get_dithered_image_fixed(test_image.copy(), k)
    
    unique_chapter = np.unique(result_chapter)
    unique_fixed   = np.unique(result_fixed)
    
    palette = [round(i * 255 / (k-1)) for i in range(k)]
    
    print(f"\nnum_colors = {k}, expected palette = {palette}")
    print(f"  Chapter code unique values : {unique_chapter}")
    print(f"  Fixed code unique values   : {unique_fixed}")
    
    chapter_correct = set(unique_chapter.tolist()).issubset(set(palette))
    fixed_correct   = set(unique_fixed.tolist()).issubset(set(palette))
    
    print(f"  Chapter code palette valid : {chapter_correct}")
    print(f"  Fixed code palette valid   : {fixed_correct}")

print("\n" + "=" * 60)
print("STEP 3: Check if error accumulation actually produces out-of-range values")
print("=" * 60)

def get_dithered_image_debug(image, num_colors):
    """Same as chapter but records out-of-range values before final quantization."""
    dithered = np.copy(image)
    h, w = dithered.shape
    for x in range(h):
        for y in range(w):
            old_pixel = dithered[x, y]
            new_pixel = find_closest_palette_color(old_pixel, num_colors)
            dithered[x, y] = new_pixel
            quant_error = old_pixel - new_pixel
            if y + 1 < w:
                dithered[x, y + 1] += quant_error * 7 / 16
            if x + 1 < h and y > 0:
                dithered[x + 1, y - 1] += quant_error * 3 / 16
            if x + 1 < h:
                dithered[x + 1, y] += quant_error * 5 / 16
            if x + 1 < h and y + 1 < w:
                dithered[x + 1, y + 1] += quant_error * 1 / 16

    out_of_range = dithered[(dithered < 0) | (dithered > 255)]
    print(f"  Out-of-range pixels after error diffusion (before final quant): {len(out_of_range)}")
    if len(out_of_range) > 0:
        print(f"  Min: {out_of_range.min():.2f}, Max: {out_of_range.max():.2f}")
    return dithered

# Use a 64x64 image for more realistic error accumulation
large_test = np.random.uniform(0, 255, (64, 64)).astype(np.float32)
for k in [2, 4]:
    print(f"\nnum_colors = {k}:")
    get_dithered_image_debug(large_test.copy(), k)
