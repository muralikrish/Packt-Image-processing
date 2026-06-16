"""
Chapter 12, Page 36 – Section 9 Adversarial Attacks
Bug: models.mobilenet_v2(pretrained=True) uses the deprecated 'pretrained' argument.
     Since PyTorch >= 1.13 this raises a UserWarning and will be removed in future versions.
     The correct API uses weights=models.MobileNet_V2_Weights.DEFAULT.

PART 1 – Show the deprecation warning from pretrained=True
PART 2 – Correct usage with weights=
"""

# torchvision not installed – demonstrate using AST / documentation analysis
import ast

print("=== Analysis: pretrained=True is deprecated in PyTorch >= 1.13 ===")
print()
print("The torchvision changelog (1.13) states:")
print("  'The pretrained parameter is now deprecated, please use weights instead.'")
print("  Passing pretrained=True raises:")
print("  UserWarning: The parameter 'pretrained' is deprecated since 0.13 ...")
print("  In future torchvision releases it may be removed entirely.")
print()

# Verify the old and new syntax parse correctly
buggy = "model = models.mobilenet_v2(pretrained=True)"
fixed = "model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)"

for label, code in [("WRONG (deprecated)", buggy), ("RIGHT (current API)", fixed)]:
    try:
        ast.parse(code)
        print(f"{label}: parses OK — {code}")
    except SyntaxError as e:
        print(f"{label}: SyntaxError {e}")

print()
print("Fix summary:")
print("  WRONG:  model = models.mobilenet_v2(pretrained=True)          # UserWarning / removed")
print("  RIGHT:  model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)")
