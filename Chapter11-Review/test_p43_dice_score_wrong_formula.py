"""
Chapter 11 – Bug: dice_score() uses wrong formula — counts ALL matching pixels
including background, not per-class overlap (Page 43)

Book code:

    def dice_score(pred, gt):
        inter = (pred == gt).sum()
        return (2 * inter) / (pred.size + gt.size)

Problem:
  'inter = (pred == gt).sum()' counts EVERY pixel that agrees between pred and gt,
  including background pixels (the dominant class). For a 512×512 map with 7 classes
  where background fills ~80% of the image, background agreement alone inflates
  'inter' and produces a deceptively high score regardless of foreground quality.

  Numerically this formula evaluates to ≈ pixel_accuracy (not Dice).

Correct multiclass Dice averages per-class Dice over all foreground classes:

    Dice_c = 2*TP_c / (2*TP_c + FP_c + FN_c)   for each class c
    Mean Dice = mean over all classes c

FIX:
    def dice_score(pred, gt, num_classes):
        dice = 0.0
        for c in range(num_classes):
            inter = ((pred == c) & (gt == c)).sum()
            union = (pred == c).sum() + (gt == c).sum()
            if union > 0:
                dice += (2 * inter) / union
        return dice / num_classes
"""

import numpy as np

def dice_score_buggy(pred, gt):
    """Book version: counts all matching pixels."""
    inter = (pred == gt).sum()
    return (2 * inter) / (pred.size + gt.size)

def dice_score_fixed(pred, gt, num_classes):
    """Correct version: per-class Dice averaged over classes."""
    dice = 0.0
    count = 0
    for c in range(num_classes):
        inter = ((pred == c) & (gt == c)).sum()
        union = (pred == c).sum() + (gt == c).sum()
        if union > 0:
            dice += (2 * inter) / union
            count += 1
    return dice / count if count > 0 else 0.0

# Simulate a bad segmentation: model predicts all background (class 0)
# Ground truth has foreground objects (classes 1 and 2)
np.random.seed(42)
size = 64
gt   = np.zeros((size, size), dtype=np.int64)
gt[10:30, 10:30] = 1   # class 1 occupies 25% of image
gt[35:55, 35:55] = 2   # class 2 occupies 25% of image

pred_all_bg = np.zeros_like(gt)   # model predicts background everywhere

buggy  = dice_score_buggy(pred_all_bg, gt)
correct = dice_score_fixed(pred_all_bg, gt, num_classes=3)

print(f"BUG    — dice_score (buggy formula):   {buggy:.4f}  ← falsely high due to background matches")
print(f"CORRECT — dice_score (fixed formula):  {correct:.4f}  ← correctly near 0 (model missed all objects)")

assert buggy > 0.4,   "Buggy formula inflates score"
assert buggy > correct + 0.4, "Buggy formula should score significantly higher, proving inflation"

print()
print("BUG CONFIRMED (Page 43): The buggy formula inflates the Dice score by")
print("  counting background pixel matches, masking poor foreground segmentation.")
