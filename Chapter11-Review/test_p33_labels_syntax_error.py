"""
Chapter 11 – Bug: SyntaxError — assignment 'LABELS =' on one line,
dict literal '{...}' on the next line (Page 33)

The book code reads:

    LABELS =
    { 0: "background", 1: "spleen", ... }

In Python, a bare assignment 'x =' followed by a newline,
then an expression on the next line is a SyntaxError.
Python expects the right-hand-side expression to START on the same line
as the '=' (or be continued with a backslash or inside brackets).

FIX: Keep the opening brace on the same line as the assignment:

    LABELS = {
        0: "background", 1: "spleen", ...
    }
"""

import ast, textwrap

# Exact pattern from the book
buggy_code = textwrap.dedent("""\
    LABELS =
    { 0: "background", 1: "spleen" }
""")

try:
    ast.parse(buggy_code)
    print("UNEXPECTED: No syntax error detected")
except SyntaxError as e:
    print(f"BUG CONFIRMED (Page 33): SyntaxError – {e}")
    print("FIX: Move the opening brace to the same line as the assignment:")
    print("  LABELS = {")
    print('      0: "background", 1: "spleen",')
    print("  }")

# Also note: LABELS was already defined identically on page 32.
# The duplicate definition on page 33 is redundant and should be removed.
print()
print("NOTE: LABELS was already defined on page 32 with identical content.")
print("      The page 33 definition is a duplicate — it should be removed.")
