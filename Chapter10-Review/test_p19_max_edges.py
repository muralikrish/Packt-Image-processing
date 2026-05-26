"""
Chapter 10 - Page 19: Mumford-Shah multi-channel edge map
Bug: np.maximum(*edges) with 3 channel edge maps silently ignores the 3rd channel.

Book code:
    result, edges = [], []
    for channel in cv2.split(f):           # f is an RGB image → 3 channels
        solver = AmbrosioTortorelliMinimizer(...)
        u, v = solver.minimize()
        result.append(u)
        edges.append(v)
    u, v = cv2.merge(result), np.maximum(*edges)

With 3-channel image, edges = [v_R, v_G, v_B].
np.maximum(*edges) expands to np.maximum(v_R, v_G, v_B).
In numpy, np.maximum(x1, x2, out=None), so v_B is used as the OUTPUT ARRAY:
  → result = max(v_R, v_G) written into v_B (not max of all three!)
  → channel B edge values are SILENTLY OVERWRITTEN and NOT included in the maximum.

Fix: Use np.maximum.reduce() or functools.reduce():
    v = np.maximum.reduce(edges)   # correctly computes max across all channels
    # OR: import functools; v = functools.reduce(np.maximum, edges)
"""
import numpy as np

print("=" * 60)
print("Mumford-Shah: np.maximum(*edges) ignores 3rd channel (Page 19)")
print("=" * 60)

# Simulate 3-channel edge maps from Ambrosio-Tortorelli
np.random.seed(42)
v_R = np.random.randint(0, 255, (4, 5), dtype=np.uint8)   # Red channel edge map
v_G = np.random.randint(0, 255, (4, 5), dtype=np.uint8)   # Green channel edge map
v_B = np.random.randint(0, 255, (4, 5), dtype=np.uint8)   # Blue channel edge map

true_max = np.stack([v_R, v_G, v_B]).max(axis=0)
print(f"\nTrue element-wise max across R,G,B channels:\n{true_max}")

# Save copies before the bug modifies them
v_R_copy = v_R.copy()
v_G_copy = v_G.copy()
v_B_copy = v_B.copy()

edges_bug = [v_R, v_G, v_B]   # same objects as above
book_result = np.maximum(*edges_bug)  # np.maximum(v_R, v_G, out=v_B) → overwrites v_B!
print(f"\nBook code result (max(R,G) only, B silently used as output buffer):\n{book_result}")
print(f"\nv_B after call (OVERWRITTEN by max(R,G)):\n{v_B}")

wrong_pixels = np.sum(book_result != true_max)
print(f"\nPixels with WRONG value: {wrong_pixels}/{true_max.size}")
print(f"Ratio wrong: {100*wrong_pixels/true_max.size:.1f}%")
print(f"CONFIRMED BUG: {wrong_pixels} pixels have incorrect edge values (B channel ignored)")

# Correct fix
edges_fix = [v_R_copy, v_G_copy, v_B_copy]   # use uncorrupted copies
correct_result = np.maximum.reduce(edges_fix)
print(f"\nFix: np.maximum.reduce(edges) result:\n{correct_result}")
print(f"Matches true max: {np.array_equal(correct_result, true_max)}")
if np.array_equal(correct_result, true_max):
    print("CONFIRMED FIX WORKS: all channels included in edge map maximum")
