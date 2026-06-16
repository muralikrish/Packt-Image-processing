"""
Chapter 12, Page 12 – Section 3.1 CNN with Attention
Bug 1: 'Import tensroflow as tf' – capital 'I' is SyntaxError; 'tensroflow' is a typo.
Bug 2: tf.keras.model.Sequential / tf.keras.model.Conv2D – wrong namespace.
       Correct: tf.keras.Sequential (or tf.keras.models.Sequential) and tf.keras.layers.Conv2D

PART 1 – Reproduce the bugs
PART 2 – Show correct versions
"""

import ast

# ---- PART 1: Bug 1 — SyntaxError in 'Import tensroflow as tf' -------------------
buggy_code = "Import tensroflow as tf"
print("=== PART 1: Bug 1 – SyntaxError ===")
try:
    ast.parse(buggy_code)
    print("No SyntaxError (unexpected)")
except SyntaxError as e:
    print(f"CONFIRMED SyntaxError: {e}")

# ---- PART 1: Bug 2 — Wrong namespace (tf.keras.model vs tf.keras.models) --------
print("\n=== PART 1: Bug 2 – Wrong Namespace (code analysis) ===")
# tf.keras.model (singular) does not exist in TensorFlow's public API.
# Verify via static analysis:
buggy_namespace = "tf.keras.model.Sequential([tf.keras.model.Conv2D(32, 3)])"
fixed_namespace  = "tf.keras.Sequential([tf.keras.layers.Conv2D(32, 3)])"

import ast
for label, code in [("WRONG", buggy_namespace), ("RIGHT", fixed_namespace)]:
    try:
        ast.parse(code)
        print(f"  {label}: '{code}' – parses OK (runtime error would occur for WRONG)")
    except SyntaxError as e:
        print(f"  {label}: SyntaxError – {e}")

print()
print("  Note: 'tf.keras.model' (singular) does not exist – it raises AttributeError at runtime.")
print("  TensorFlow's API is:  tf.keras.models  (plural, for Model/Sequential)  and")
print("                        tf.keras.layers  (for Conv2D, Dense, etc.)")

print("\nFix summary:")
print("  WRONG:  Import tensroflow as tf          # SyntaxError: capital I + typo")
print("  RIGHT:  import tensorflow as tf")
print()
print("  WRONG:  tf.keras.model.Sequential        # AttributeError: no 'model' attribute")
print("  RIGHT:  tf.keras.Sequential  (or tf.keras.models.Sequential)")
print()
print("  WRONG:  tf.keras.model.Conv2D            # AttributeError")
print("  RIGHT:  tf.keras.layers.Conv2D")
