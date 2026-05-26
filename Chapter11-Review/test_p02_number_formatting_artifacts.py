"""
Chapter 11 – Bug: PDF typesetting artifacts — spaces inside numeric literals
cause SyntaxError if code is copied directly (Page 2)

The SAM SamAutomaticMaskGenerator call in the PDF renders as:

    mask_generator = SamAutomaticMaskGenerator(   # Optimized Mask Generatorr
        sam, points_per_side = 1 6 , pred_iou_thresh = 0 .88 ,
        stability_score_thresh = 0.92 , crop_n_layers = 1 ,
        min_mask_region_area = 1 00 )

Three numeric literals have a space within them due to PDF typesetting:
  - '1 6'   instead of  16
  - '0 .88' instead of  0.88
  - '1 00'  instead of  100

In Python, spaces inside a numeric literal are a SyntaxError.
Also 'Generatorr' in the comment has a double 'r' (typo).

FIX: Correct the three numeric literals and the comment typo:

    mask_generator = SamAutomaticMaskGenerator(   # Optimized Mask Generator
        sam, points_per_side=16, pred_iou_thresh=0.88,
        stability_score_thresh=0.92, crop_n_layers=1,
        min_mask_region_area=100)
"""

import ast

cases = [
    ("1 6",   "16"),
    ("0 .88", "0.88"),
    ("1 00",  "100"),
]

for buggy_num, fixed_num in cases:
    buggy_code = f"x = {buggy_num}"
    fixed_code = f"x = {fixed_num}"
    try:
        ast.parse(buggy_code)
        print(f"UNEXPECTED — no error for: {buggy_num!r}")
    except SyntaxError:
        try:
            ast.parse(fixed_code)
            print(f"BUG CONFIRMED (Page 2): '{buggy_num}' is a SyntaxError (PDF artifact: space inside number)")
            print(f"  FIX: change to '{fixed_num}'")
        except Exception as e:
            print(f"Fixed version also failed: {e}")

print()
print("Additional: 'Generatorr' (double r) in comment is a typo → 'Generator'")
