"""
Chapter 12, Page 37 – Section 9 FGSM: decode_predictions() is a Keras function
Bug: The book uses `decode_predictions(output)` with a PyTorch model output.
     `decode_predictions` belongs to tf.keras.applications.imagenet_utils (Keras/TF).
     The model in this example is loaded via torchvision (PyTorch), so this is a
     framework mismatch that would cause an ImportError or produce wrong results.

PART 1 – Show the Keras function exists but is incompatible with PyTorch tensors
PART 2 – Correct PyTorch approach using weights.meta["categories"]
"""

# torchvision/torch not installed – demonstrate using import inspection
print("=== PART 1: decode_predictions is a Keras/TF function, not PyTorch ===")

# Try importing the Keras function
try:
    from keras.applications.imagenet_utils import decode_predictions
    print("Found decode_predictions in keras.applications.imagenet_utils")
except ImportError:
    pass

try:
    from tensorflow.keras.applications.imagenet_utils import decode_predictions
    print("Found decode_predictions in tensorflow.keras")
except ImportError:
    pass

# The book uses a PyTorch model but calls decode_predictions (Keras function)
print()
print("Book code (page 37):")
print("  model = models.mobilenet_v2(pretrained=True)    # PyTorch model")
print("  ...")
print("  preds = decode_predictions(output)              # Keras function!")
print()
print("PROBLEM: decode_predictions is from tf.keras.applications.imagenet_utils.")
print("         The output here is a PyTorch tensor – wrong framework.")
print("         This will cause ImportError (if Keras not installed) or incorrect")
print("         results (if accidentally both frameworks are present).")

print("\n=== PART 2: Correct PyTorch approach ===")
print("The correct PyTorch equivalent is:")
print()
print("  weights    = models.MobileNet_V2_Weights.DEFAULT")
print("  categories = weights.meta['categories']    # list of 1000 ImageNet class names")
print("  probs      = torch.softmax(output, dim=1)")
print("  top5_probs, top5_idx = probs.topk(5)")
print("  for i in range(5):")
print("      print(categories[top5_idx[0][i].item()], top5_probs[0][i].item())")
print()
print("Fix summary:")
print("  WRONG:  preds = decode_predictions(output)    # Keras fn; output is PyTorch tensor")
print("  RIGHT:  use weights.meta['categories'] + torch.softmax + .topk()")
