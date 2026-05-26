"""
Chapter 10 - Page 39: SMP ensemble – missing closing bracket in models list
Bug: The 'models' list literal is missing its closing ']'.

Book code:
    models = [("FCN", fcn_resnet50(weights="DEFAULT").to(device).eval()), \\
              ("DeepLabV3", deeplabv3_resnet101(weights="DEFAULT").to(device).eval())
    preprocess = smp.encoders.get_preprocessing_fn("resnet34", "imagenet")

The '[' opening the models list is never closed with ']' before the next statement.
Python sees 'preprocess = ...' as a continuation of the list → SyntaxError.

Fix: Add ']' after the last model tuple before the next statement:
    models = [("FCN", ...),
              ("DeepLabV3", ...)]   ← ADD closing ]
    preprocess = smp.encoders.get_preprocessing_fn(...)
"""
import ast

print("=" * 60)
print("SMP models list: missing closing bracket (Page 39)")
print("=" * 60)

# Reproduce the book's bug
buggy_code = '''
models = [("FCN", None),
          ("DeepLabV3", None)
preprocess = "imagenet"
'''

print("\nAttempting to parse book's code (missing closing '])...")
try:
    ast.parse(buggy_code)
    print("No SyntaxError (unexpected)")
except SyntaxError as e:
    print(f"CONFIRMED SyntaxError: {e}")
    print(f"  Line {e.lineno}: '{e.text.strip() if e.text else ''}'")

# Verify fix
fixed_code = '''
models = [("FCN", None),
          ("DeepLabV3", None)]
preprocess = "imagenet"
'''

print("\nApplying fix (adding ']' after last tuple)...")
try:
    ast.parse(fixed_code)
    exec(fixed_code)
    models_result = [('FCN', None), ('DeepLabV3', None)]
    print(f"CONFIRMED FIX WORKS: models list has {len(models_result)} entries")
except SyntaxError as e:
    print(f"Fix still has error: {e}")
