"""
Test for Comment 20:
    Time the fuzzy_image_enhancement() nested pixel loop on different image sizes
    to validate the claim that it takes "several minutes" for a 512x512 image.
"""
import numpy as np
import cv2
import time

try:
    import skfuzzy as fuzz
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'scikit-fuzzy', '-q'])
    import skfuzzy as fuzz

# ── Setup fuzzy membership functions (same as chapter) ───────────────────────

x = np.arange(0, 256, 1)
img_min, img_max = 0, 255
range_width = img_max - img_min
low  = img_min + 0.25 * range_width   # 63.75
mid  = img_min + 0.50 * range_width   # 127.5
high = img_min + 0.75 * range_width   # 191.25

input_dark   = fuzz.trapmf(x, [img_min, img_min, low, mid])
input_medium = fuzz.trimf(x,  [low, mid, high])
input_bright = fuzz.trapmf(x, [mid, high, img_max, img_max])

output_darker   = fuzz.trapmf(x, [0,   0,   30,  100])
output_enhanced = fuzz.trimf(x,  [50,  128, 255])
output_brighter = fuzz.trapmf(x, [150, 200, 255, 255])

def fuzzy_enhance_pixel(value):
    dark_level   = fuzz.interp_membership(x, input_dark,   value)
    medium_level = fuzz.interp_membership(x, input_medium, value)
    bright_level = fuzz.interp_membership(x, input_bright, value)
    rule_darker   = np.fmin(dark_level,   output_darker)
    rule_enhanced = np.fmin(medium_level, output_enhanced)
    rule_brighter = np.fmin(bright_level, output_brighter)
    aggregated = np.fmax(rule_darker, np.fmax(rule_enhanced, rule_brighter))
    return fuzz.defuzz(x, aggregated, 'centroid')

def fuzzy_image_enhancement(img_gray):
    img_out = np.zeros_like(img_gray, dtype=np.uint8)
    h, w = img_gray.shape
    for i in range(h):
        for j in range(w):
            pixel = img_gray[i, j]
            enhanced_val = fuzzy_enhance_pixel(pixel)
            img_out[i, j] = np.clip(enhanced_val, 0, 255)
    return img_out

# ── Time on increasing image sizes ───────────────────────────────────────────

print("=" * 65)
print("Comment 20 — Fuzzy loop performance benchmark")
print("=" * 65)
print(f"\n{'Size':>12} | {'Pixels':>10} | {'Time (s)':>10} | {'Projected 512x512':>20}")
print("-" * 65)

times = {}
for size in [8, 16, 32]:
    img = np.random.randint(0, 256, (size, size), dtype=np.uint8)
    t0 = time.time()
    fuzzy_image_enhancement(img)
    elapsed = time.time() - t0
    times[size] = elapsed
    pixels = size * size
    # Extrapolate to 512x512
    projected = (elapsed / pixels) * (512 * 512)
    print(f"{size:>4}x{size:<4}     | {pixels:>10,} | {elapsed:>10.3f} | {projected:>18.1f}s  (~{projected/60:.1f} min)")

# Calculate time-per-pixel
pixels_32 = 32 * 32
time_per_pixel = times[32] / pixels_32
projected_512 = time_per_pixel * 512 * 512

print(f"\nTime per pixel: {time_per_pixel*1000:.3f} ms")
print(f"\nProjected time for 512x512 ({512*512:,} pixels):")
print(f"  => {projected_512:.1f} seconds (~{projected_512/60:.1f} minutes)")

if projected_512 > 60:
    print(f"\nVERDICT: Comment 20 CONFIRMED ✓ — estimated {projected_512/60:.1f} min for 512x512")
else:
    print(f"\nVERDICT: Comment 20 INVALID — only {projected_512:.1f}s for 512x512")
