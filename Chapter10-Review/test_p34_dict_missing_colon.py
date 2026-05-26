"""
Chapter 10 - Page 34: FCN/DeepLab models_dict – missing colon SyntaxError
Bug: The 'DeepLab-R50' entry in the dict is missing the colon ':' after the key.

Book code:
    models_dict = {"FCN-R50": \
        fcn_resnet50(...),
        "DeepLab-R50" deeplabv3_resnet50(...)   ← MISSING COLON after key
        ...
    }

This is a SyntaxError: 'invalid syntax' on the "DeepLab-R50" line.

Fix: Add ':' after "DeepLab-R50":
    "DeepLab-R50": deeplabv3_resnet50(...)
"""
import ast

print("=" * 60)
print("models_dict: missing colon after 'DeepLab-R50' (Page 34)")
print("=" * 60)

# Reproduce the book's bug
buggy_code = '''
models_dict = {"FCN-R50": None,
               "DeepLab-R50" None}
'''

print("\nAttempting to parse book's code (missing colon)...")
try:
    ast.parse(buggy_code)
    print("No SyntaxError (unexpected)")
except SyntaxError as e:
    print(f"CONFIRMED SyntaxError: {e}")
    print(f"  Line {e.lineno}: '{e.text.strip() if e.text else ''}'")

# Verify fix
fixed_code = '''
models_dict = {"FCN-R50": None,
               "DeepLab-R50": None}
'''

print("\nApplying fix (adding ':' after 'DeepLab-R50')...")
try:
    ast.parse(fixed_code)
    print("CONFIRMED FIX WORKS: code parses without error")
except SyntaxError as e:
    print(f"Fix still has error: {e}")
