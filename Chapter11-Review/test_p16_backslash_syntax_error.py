"""
Chapter 11 – Bug: Backslash line continuation causes SyntaxError (Page 16)

The book code reads:

    pcd_semantic = pcd_semantic.translate(-pcd_semantic.get_center()) \\
    o3d.visualization.draw_plotly([pcd_semantic])

The backslash continuation after the closing ')' joins the two lines into:

    pcd_semantic = pcd_semantic.translate(...) o3d.visualization.draw_plotly(...)

This is not a valid Python expression — two expressions placed side-by-side
without an operator between them is a SyntaxError.

FIX: Remove the backslash and put both statements on separate lines:

    pcd_semantic = pcd_semantic.translate(-pcd_semantic.get_center())
    o3d.visualization.draw_plotly([pcd_semantic])
"""

import ast, textwrap

# Exact pattern from the book (using repr to avoid real syntax error here)
buggy_code = textwrap.dedent("""\
    pcd_semantic = pcd_semantic.translate(-pcd_semantic.get_center()) \\
    o3d.visualization.draw_plotly([pcd_semantic])
""")

try:
    ast.parse(buggy_code)
    print("UNEXPECTED: No syntax error detected")
except SyntaxError as e:
    print(f"BUG CONFIRMED (Page 16): SyntaxError – {e}")
    print("FIX: Split into two separate statements:")
    print("  pcd_semantic = pcd_semantic.translate(-pcd_semantic.get_center())")
    print("  o3d.visualization.draw_plotly([pcd_semantic])")
