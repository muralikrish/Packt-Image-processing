"""
Chapter 11 – Bug: 'base_kwargs' is undefined — SwinUNETR cannot be instantiated (Page 32)

The Swin-UNETR model is created with:

    model = SwinUNETR(**base_kwargs).to(device)

But 'base_kwargs' (a dict containing the model's construction parameters such as
in_channels, out_channels, img_size, feature_size, etc.) is never defined anywhere
in the code shown on pages 31–33. Python raises NameError at model creation.

The text describes the parameters: "SwinUNETR() with parameters such as
in_channels=1, out_channels=14, and feature_size=48" — but these are only
mentioned in the description, not assembled into a 'base_kwargs' dict.

FIX: Add the base_kwargs dictionary before the model instantiation:

    base_kwargs = dict(
        img_size     = (96, 96, 96),
        in_channels  = 1,
        out_channels = 14,
        feature_size = 48,
        use_checkpoint = True,
    )
    model = SwinUNETR(**base_kwargs).to(device)
"""

# Simulate the book code without monai/torch
try:
    class SwinUNETR:
        def __init__(self, **kwargs):
            pass
        def to(self, device):
            return self

    model = SwinUNETR(**base_kwargs).to("cpu")   # base_kwargs is not defined
    print("UNEXPECTED: No error raised")
except NameError as e:
    print(f"BUG CONFIRMED (Page 32): NameError – {e}")
    print("FIX: Define base_kwargs before model instantiation:")
    print("  base_kwargs = dict(")
    print("      img_size=(96, 96, 96),")
    print("      in_channels=1,")
    print("      out_channels=14,")
    print("      feature_size=48,")
    print("      use_checkpoint=True,")
    print("  )")
