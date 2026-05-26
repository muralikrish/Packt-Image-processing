"""
Chapter 10 - Page 32: SLIC ensemble segmentation
Bug: slic() called with 'ax_num_iter=160' which is NOT a valid parameter.
The correct parameter name is 'max_num_iter'.

Book code:
    seg2 = slic(coins, n_segments=200, ax_num_iter=160, ...)

Fix:
    seg2 = slic(coins, n_segments=200, max_num_iter=160, ...)
"""
import numpy as np
import inspect

print("=" * 60)
print("SLIC: ax_num_iter invalid parameter (Page 32)")
print("=" * 60)

try:
    from skimage.segmentation import slic
    from skimage import data

    # Check valid parameters for slic()
    sig = inspect.signature(slic)
    params = list(sig.parameters.keys())
    print(f"\nslic() valid parameters: {params}")
    print(f"\n'ax_num_iter' in params: {'ax_num_iter' in params}")
    print(f"'max_num_iter' in params: {'max_num_iter' in params}")

    # Test with book's (wrong) parameter
    coins = data.coins()
    print("\nAttempting slic() with ax_num_iter=160 (book code)...")
    try:
        seg = slic(coins, n_segments=200, ax_num_iter=160, sigma=1,
                   compactness=0.75, channel_axis=None, start_label=0)
        print("No error (unexpected)")
    except TypeError as e:
        print(f"CONFIRMED TypeError: {e}")

    # Test with correct parameter
    print("\nApplying fix: max_num_iter=160...")
    try:
        seg = slic(coins, n_segments=200, max_num_iter=160, sigma=1,
                   compactness=0.75, channel_axis=None, start_label=0)
        print(f"CONFIRMED FIX WORKS: slic produced labels with {seg.max()+1} segments")
    except Exception as e:
        print(f"Fix also failed: {e}")

except ImportError as e:
    print(f"Import error: {e}")
