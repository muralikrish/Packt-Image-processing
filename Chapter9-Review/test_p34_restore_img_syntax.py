"""
Chapter 9 - Page 34: InstructIR restore_img() - multi-line ternary SyntaxError

The book (page 34) shows:

    def restore_img (self, img, prompt, load_img_file=True):
        image = load_img(img) if load_img_file
        else (img / img.max()).astype(np.float32)

In Python 3, the ternary conditional expression (x if cond else y) CANNOT span
two separate lines without a backslash continuation or enclosing parentheses.
Python will raise a SyntaxError when parsing this.

This test verifies the SyntaxError and shows the fix.
"""
import ast, textwrap

print("=" * 60)
print("InstructIR restore_img(): Multi-line ternary SyntaxError (Page 34)")
print("=" * 60)

# ── PART 1: Demonstrate the SyntaxError produced by the book snippet ──────────
buggy_code = textwrap.dedent("""\
    def restore_img(img, prompt, load_img_file=True):
        image = load_img(img) if load_img_file
        else (img / img.max()).astype(float)
        return image
""")

print("\nBook code (as printed):")
print("  " + buggy_code.replace('\n', '\n  '))

try:
    ast.parse(buggy_code)
    print("  Parsed OK — TEST INVALID")
except SyntaxError as e:
    print(f"  CONFIRMED SyntaxError: {e}")
    print(f"  Line {e.lineno}: '{e.text.strip() if e.text else '?'}'")

# ── PART 2: Show fixed version ────────────────────────────────────────────────
fixed_code = textwrap.dedent("""\
    def restore_img(img, prompt, load_img_file=True):
        image = load_img(img) if load_img_file else (img / img.max()).astype(float)
        return image
""")

print("\nFixed code (ternary on one line):")
print("  " + fixed_code.replace('\n', '\n  '))
try:
    ast.parse(fixed_code)
    print("  Parses OK ✓")
except SyntaxError as e:
    print(f"  Still fails: {e}")

# Alternative: parentheses
fixed_paren_code = textwrap.dedent("""\
    def restore_img(img, prompt, load_img_file=True):
        image = (load_img(img) if load_img_file
                 else (img / img.max()).astype(float))
        return image
""")
print("\nAlternative fix (parentheses for line continuation):")
print("  " + fixed_paren_code.replace('\n', '\n  '))
try:
    ast.parse(fixed_paren_code)
    print("  Parses OK ✓")
except SyntaxError as e:
    print(f"  Still fails: {e}")

print()
print("CONCLUSION:")
print("  The book shows a ternary expression broken across two lines without")
print("  line continuation. Python 3 raises SyntaxError.")
print("  This may be a PDF formatting artefact (line break in PDF layout),")
print("  but readers copying this code verbatim will encounter a SyntaxError.")
print()
print("FIX: Keep the ternary on one line:")
print("  image = load_img(img) if load_img_file else (img / img.max()).astype(np.float32)")
