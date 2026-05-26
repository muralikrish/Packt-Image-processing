"""
Chapter 10 - Page 37: evaluate_single() – division expression split across lines
Bug: A division is split across two lines without backslash continuation or parentheses.

Book code:
    acc = np.sum(seg_map[ground_truth != 19] == ground_truth[ground_truth != 19]) /
    np.sum(ground_truth != 19)

In Python, a newline after a binary operator (/) outside brackets is a SyntaxError.

Fix: Wrap in parentheses:
    acc = (np.sum(seg_map[ground_truth != 19] == ground_truth[ground_truth != 19]) /
           np.sum(ground_truth != 19))
OR use a backslash continuation:
    acc = np.sum(seg_map[ground_truth != 19] == ground_truth[ground_truth != 19]) \\
          / np.sum(ground_truth != 19)
"""
import ast

print("=" * 60)
print("evaluate_single: split division across lines (Page 37)")
print("=" * 60)

# Reproduce the book's bug
buggy_code = '''
import numpy as np
def evaluate_single(seg_map, ground_truth):
    acc = np.sum(seg_map[ground_truth != 19] == ground_truth[ground_truth != 19]) /
    np.sum(ground_truth != 19)
    return acc
'''

print("\nAttempting to parse book's code (division split across lines)...")
try:
    ast.parse(buggy_code)
    print("No SyntaxError (unexpected)")
except SyntaxError as e:
    print(f"CONFIRMED SyntaxError: {e}")
    print(f"  Line {e.lineno}: '{e.text.strip() if e.text else ''}'")

# Verify fix using parentheses
fixed_code = '''
import numpy as np
def evaluate_single(seg_map, ground_truth):
    acc = (np.sum(seg_map[ground_truth != 19] == ground_truth[ground_truth != 19]) /
           np.sum(ground_truth != 19))
    return acc
'''

print("\nApplying fix (wrapping in parentheses)...")
try:
    ast.parse(fixed_code)
    print("CONFIRMED FIX WORKS: code parses without error")
    # Functional test
    import numpy as np
    gt = np.array([0, 1, 2, 19, 5, 19])
    pred = np.array([0, 1, 9, 19, 5, 19])
    acc = (np.sum(pred[gt != 19] == gt[gt != 19]) / np.sum(gt != 19))
    print(f"  Test acc = {acc:.4f} (correct = {3/4:.4f})")
except SyntaxError as e:
    print(f"Fix still has error: {e}")
