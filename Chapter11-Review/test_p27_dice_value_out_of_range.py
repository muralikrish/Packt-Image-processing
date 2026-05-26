"""
Chapter 11 – Bug: Dice score values > 1 printed as output (Page 26-27)

The training loop prints:
    # Mean Dice : 7.3340   (Epoch 25)
    # Mean Dice : 7.3376   (Final test)

The Dice coefficient is defined on [0, 1]; values above 1 are mathematically
impossible. This indicates that the DiceScore metric from torchmetrics is either:

  a) Configured with average='none', returning per-class scores that are then
     summed instead of averaged (e.g., 23 classes × ~0.32 each ≈ 7.3), OR
  b) The metric accumulator is never reset between epochs, causing the running
     total to drift outside [0, 1].

Demonstration: summing 23 per-class Dice values gives a number > 1
"""

# Demonstrate why summing per-class Dice values exceeds 1
num_classes = 23

# Suppose each class has a Dice of ~0.32 (plausible for 23-class segmentation)
per_class_dice = [0.32] * num_classes
mean_dice_correct  = sum(per_class_dice) / num_classes   # 0.32  (correct)
total_dice_wrong   = sum(per_class_dice)                  # 7.36  (what the book prints)

print(f"Per-class Dice (each): {per_class_dice[0]:.4f}")
print(f"Correct  mean Dice (average):  {mean_dice_correct:.4f}  ← valid")
print(f"Incorrect sum  Dice (sum):     {total_dice_wrong:.4f}  ← IMPOSSIBLE for Dice")

assert 0 <= mean_dice_correct <= 1, "Correct mean should be in [0, 1]"
assert total_dice_wrong > 1, "Sum of per-class Dice CAN exceed 1 — this is the bug"

print()
print("BUG CONFIRMED (Page 27): Dice values of 7.33–7.34 are outside [0, 1].")
print("FIX: Configure DiceScore with average='macro' (or divide by num_classes):")
print("  from torchmetrics.segmentation import DiceScore")
print("  dice_metric = DiceScore(num_classes=NUM_CLASSES, average='macro')")
