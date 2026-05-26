"""
Chapter 10 - Page 36: TF DeepLab model loading – broken variable name syntax
Bug: 'MODEL_' appears immediately before a string literal, creating a SyntaxError.

Book code:
    tar = tarfile.open(MODEL_ "models/deeplab_model.tar.gz")

'MODEL_' is an incomplete/broken variable name immediately adjacent to a string literal.
Python sees this as invalid syntax (you can't have a name immediately before a string).

Fix: Use the string literal directly or define the variable properly:
    MODEL_PATH = "models/deeplab_model.tar.gz"
    tar = tarfile.open(MODEL_PATH)
OR simply:
    tar = tarfile.open("models/deeplab_model.tar.gz")
"""
import ast

print("=" * 60)
print("TF DeepLab: MODEL_ string syntax error (Page 36)")
print("=" * 60)

# Reproduce the book's bug
buggy_code = '''
import tarfile
tar = tarfile.open(MODEL_ "models/deeplab_model.tar.gz")
'''

print("\nAttempting to parse book's code (MODEL_ followed by string)...")
try:
    ast.parse(buggy_code)
    print("No SyntaxError (unexpected)")
except SyntaxError as e:
    print(f"CONFIRMED SyntaxError: {e}")
    print(f"  Line {e.lineno}: '{e.text.strip() if e.text else ''}'")

# Verify fix option 1: define MODEL_PATH properly
fixed_code = '''
import tarfile
MODEL_PATH = "models/deeplab_model.tar.gz"
# tar = tarfile.open(MODEL_PATH)  # would work if file existed
print("CONFIRMED FIX WORKS: MODEL_PATH defined and used correctly")
'''

print("\nApplying fix (define MODEL_PATH = '...')...")
try:
    ast.parse(fixed_code)
    print("CONFIRMED FIX PARSES: no SyntaxError")
except SyntaxError as e:
    print(f"Fix still has error: {e}")
