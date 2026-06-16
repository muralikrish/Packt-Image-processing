"""
Chapter 12, Page 12 – Section 3.1 ChannelAttention class
Bug: Inside call(), the max_pool branch uses bare `shared_layer_one(max_pool)` and
     `shared_layer_two(max_pool)` without the `self.` prefix, while the avg_pool branch
     correctly uses `self.shared_layer_one` and `self.shared_layer_two`.
     This causes NameError at runtime because the names are not in the local scope.
Also: `filters` is referenced inside Reshape but is not passed as an argument or defined
     in the enclosing scope shown.

PART 1 – Reproduce the NameError
PART 2 – Show the corrected class
"""

# Tests using pure Python – no TensorFlow required
# The bug is the missing 'self.' on the max_pool branch of call()

# ---- PART 1: Reproduce the NameError using plain Python classes ----------------
print("=== PART 1: Missing self. – NameError ===")

class ChannelAttentionBuggy:
    """Pure-Python analogue – shows the NameError from missing self."""
    def __init__(self):
        self.shared_layer_one = lambda x: x * 0.5   # simulated Dense
        self.shared_layer_two = lambda x: x * 0.3   # simulated Dense

    def call(self, inputs):
        avg_pool = sum(inputs) / len(inputs)         # simulate GlobalAveragePooling
        avg_pool = self.shared_layer_one(avg_pool)   # correct: self.
        avg_pool = self.shared_layer_two(avg_pool)   # correct: self.

        max_pool = max(inputs)                       # simulate GlobalMaxPooling
        # BUG: missing self. – these names are not defined in local scope:
        max_pool = shared_layer_one(max_pool)        # <-- NameError
        max_pool = shared_layer_two(max_pool)        # <-- NameError
        return avg_pool + max_pool

try:
    layer = ChannelAttentionBuggy()
    _ = layer.call([1.0, 2.0, 3.0])
    print("No error (unexpected)")
except NameError as e:
    print(f"CONFIRMED NameError: {e}")

# ---- PART 2: Fixed class (self. added) ----------------------------------------
print("\n=== PART 2: Fixed ChannelAttention (self. added) ===")

class ChannelAttentionFixed:
    def __init__(self):
        self.shared_layer_one = lambda x: x * 0.5
        self.shared_layer_two = lambda x: x * 0.3

    def call(self, inputs):
        avg_pool = sum(inputs) / len(inputs)
        avg_pool = self.shared_layer_one(avg_pool)
        avg_pool = self.shared_layer_two(avg_pool)

        max_pool = max(inputs)
        max_pool = self.shared_layer_one(max_pool)   # FIX: self.
        max_pool = self.shared_layer_two(max_pool)   # FIX: self.
        return avg_pool + max_pool

layer_fixed = ChannelAttentionFixed()
result = layer_fixed.call([1.0, 2.0, 3.0])
print(f"Fixed ChannelAttention result: {result:.4f}  ← no NameError")

print("\nFix summary:")
print("  WRONG:  max_pool = shared_layer_one(max_pool)   # NameError")
print("  RIGHT:  max_pool = self.shared_layer_one(max_pool)")
print()
print("  WRONG:  max_pool = shared_layer_two(max_pool)   # NameError")
print("  RIGHT:  max_pool = self.shared_layer_two(max_pool)")
