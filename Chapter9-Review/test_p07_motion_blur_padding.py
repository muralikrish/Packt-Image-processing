"""
Chapter 9 - Page 7: Motion blur kernel zero-padding
Tests whether the padding formula ((pad_y, pad_y+1), (pad_x, pad_x+1)) produces
a kernel of the correct size to match the image.

Bug: For images where (H - kernel_size) is EVEN (same parity, e.g. H=512 even,
kernel_size=21 odd → H-k=491 odd → OK; but H=513 odd, kernel_size=21 odd → H-k=492 even → FAILS)
"""
import numpy as np

kernel_size = 21
mblur_kernel = np.zeros((kernel_size, kernel_size))
mblur_kernel[int((kernel_size - 1) / 2), :] = np.ones(kernel_size)
mblur_kernel = mblur_kernel / kernel_size

print("=" * 60)
print("Testing zero-padding formula from page 7:")
print("  np.pad(mblur_kernel, ((pad_y, pad_y+1), (pad_x, pad_x+1)), 'constant')")
print("=" * 60)

test_shapes = [
    (512, 512, "even H, even W (e.g. standard 512x512 jpeg)"),
    (513, 513, "odd H, odd W"),
    (512, 513, "even H, odd W"),
    (600, 800, "even H, even W (landscape)"),
    (481, 641, "odd H, odd W (common camera resolution)"),
]

for H, W, desc in test_shapes:
    pad_y = (H - kernel_size) // 2
    pad_x = (W - kernel_size) // 2
    try:
        padded = np.pad(mblur_kernel, ((pad_y, pad_y + 1), (pad_x, pad_x + 1)), 'constant')
        match = padded.shape == (H, W)
        status = "PASS" if match else "FAIL"
        print(f"  {status}: Image shape {H}x{W} ({desc})")
        print(f"         pad_y={pad_y}, pad_x={pad_x} → padded shape={padded.shape}, expected=({H},{W})")
        if not match:
            extra_rows = padded.shape[0] - H
            extra_cols = padded.shape[1] - W
            print(f"         ERROR: kernel is {extra_rows} row(s) and {extra_cols} col(s) too large!")
    except Exception as e:
        print(f"  ERROR for shape {H}x{W}: {e}")

print()
print("=" * 60)
print("ROOT CAUSE ANALYSIS:")
print("The formula pads with (pad_y, pad_y+1) which adds an extra +1 row/col.")
print("This is correct ONLY when (H - kernel_size) is ODD (floor division loses .5)")
print("(H-k) even → pad_y = (H-k)//2 exact → kernel gets extra row → shape = H+1")
print()
print("FIX: Use numpy's own asymmetric calculation:")
print("  pad_y_top = (H - kernel_size) // 2")
print("  pad_y_bot = H - kernel_size - pad_y_top")
print("  np.pad(mblur_kernel, ((pad_y_top, pad_y_bot), (pad_x_top, pad_x_bot)), 'constant')")
print()

# Show the fixed version
print("FIXED version test:")
for H, W, desc in test_shapes:
    pad_y_top = (H - kernel_size) // 2
    pad_y_bot = H - kernel_size - pad_y_top
    pad_x_top = (W - kernel_size) // 2
    pad_x_bot = W - kernel_size - pad_x_top
    padded_fixed = np.pad(mblur_kernel, ((pad_y_top, pad_y_bot), (pad_x_top, pad_x_bot)), 'constant')
    match = padded_fixed.shape == (H, W)
    status = "PASS" if match else "FAIL"
    print(f"  {status}: Image shape {H}x{W} ({desc}) → padded shape={padded_fixed.shape}")
