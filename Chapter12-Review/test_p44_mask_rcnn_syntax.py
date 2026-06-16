"""
Chapter 12, Page 44 – Section 12 Mask R-CNN
Bug: The multi-value assignment is split across two lines without parentheses or
     backslash continuation, causing a SyntaxError in Python.

Book code (as shown in PDF):
    boxes, scores, labels, masks = outputs["boxes"], outputs["scores"],
                                    outputs["labels"], outputs["masks"]

PART 1 – Show the SyntaxError
PART 2 – Show the correct fixed versions
"""

import ast

print("=== PART 1: SyntaxError in multi-line tuple assignment ===")

buggy_code = '''
boxes, scores, labels, masks = outputs["boxes"], outputs["scores"],
                                outputs["labels"], outputs["masks"]
'''

try:
    ast.parse(buggy_code)
    print("No SyntaxError (unexpected)")
except SyntaxError as e:
    print(f"CONFIRMED SyntaxError: {e}")

print("\n=== PART 2: Correct versions ===")

# Fix 1: Wrap right-hand side in parentheses (recommended)
fix1 = '''
boxes, scores, labels, masks = (outputs["boxes"], outputs["scores"],
                                 outputs["labels"], outputs["masks"])
'''
try:
    ast.parse(fix1)
    print("Fix 1 (parentheses) parses OK ✓")
except SyntaxError as e:
    print(f"Fix 1 SyntaxError: {e}")

# Fix 2: Single line
fix2 = '''
boxes, scores, labels, masks = outputs["boxes"], outputs["scores"], outputs["labels"], outputs["masks"]
'''
try:
    ast.parse(fix2)
    print("Fix 2 (single line) parses OK ✓")
except SyntaxError as e:
    print(f"Fix 2 SyntaxError: {e}")

# Fix 3: Backslash continuation
fix3 = '''
boxes, scores, labels, masks = outputs["boxes"], outputs["scores"], \\
                                outputs["labels"], outputs["masks"]
'''
try:
    ast.parse(fix3)
    print("Fix 3 (backslash) parses OK ✓")
except SyntaxError as e:
    print(f"Fix 3 SyntaxError: {e}")

print("\nFix summary:")
print("  WRONG (SyntaxError):")
print('      boxes, scores, labels, masks = outputs["boxes"], outputs["scores"],')
print('                                      outputs["labels"], outputs["masks"]')
print()
print("  RIGHT (wrap in parentheses):")
print('      boxes, scores, labels, masks = (outputs["boxes"], outputs["scores"],')
print('                                       outputs["labels"], outputs["masks"])')
