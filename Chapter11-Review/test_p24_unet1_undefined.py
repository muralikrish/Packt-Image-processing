"""
Chapter 11 – Bug: 'unet1' is undefined — model was created as 'unet' (Page 24)

The U-Net model is defined as:

    unet = unet_model((img_height, img_width, num_channels))   # page 23

But the evaluation call on page 24 references 'unet1':

    evaluate_model(unet1, test_dataset)   # NameError: 'unet1' is not defined

The variable 'unet1' is never assigned anywhere.

FIX: Replace 'unet1' with 'unet':

    evaluate_model(unet, test_dataset)
"""

# Simulate the book code
def evaluate_model(model, dataset):
    print("Evaluating model:", model)

# Page 23: model is created as 'unet'
unet = "MyUNetModel"

# Page 24: evaluation uses the wrong name 'unet1'
try:
    evaluate_model(unet1, None)   # NameError: name 'unet1' is not defined
    print("UNEXPECTED: No error raised")
except NameError as e:
    print(f"BUG CONFIRMED (Page 24): NameError – {e}")
    print("FIX: Change 'evaluate_model(unet1, ...)' to 'evaluate_model(unet, ...)'")
