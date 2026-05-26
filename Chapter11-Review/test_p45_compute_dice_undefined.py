"""
Chapter 11 – Bug: 'compute_dice' is called but never defined (Page 45)

The full-image inference reconstruction ends with:

    dice = compute_dice(pred_full, gt, NUM_CLASSES)
    print(" Dice Score:", dice)

However, 'compute_dice' is never defined anywhere in the chapter.
The only dice-related function defined is 'dice_score' (page 43), which itself
has the wrong formula (see Comment 10 / test_p43_dice_score_wrong_formula.py).

Python raises a NameError at the compute_dice() call.

FIX: Replace the undefined call with a correct per-class dice computation:

    def compute_dice(pred, gt, num_classes):
        dice = 0.0
        count = 0
        for c in range(num_classes):
            inter = ((pred == c) & (gt == c)).sum()
            union = (pred == c).sum() + (gt == c).sum()
            if union > 0:
                dice += (2 * inter) / union
                count += 1
        return dice / count if count > 0 else 0.0

    dice = compute_dice(pred_full, gt, NUM_CLASSES)
"""

import numpy as np

# Simulate the end of the tiled-inference block
NUM_CLASSES = 7
pred_full = np.zeros((512, 512), dtype=np.uint8)
gt        = np.zeros((512, 512), dtype=np.int64)

try:
    dice = compute_dice(pred_full, gt, NUM_CLASSES)   # NameError: not defined
    print("UNEXPECTED: No error raised")
except NameError as e:
    print(f"BUG CONFIRMED (Page 45): NameError – {e}")
    print("FIX: Define compute_dice() with a proper per-class Dice formula.")
    print("     (See also Comment 10 — the existing dice_score() on page 43 has the wrong formula.)")
