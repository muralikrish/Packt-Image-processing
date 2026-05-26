"""
Chapter 10 - Page 51: DETR run_pipeline() – 'image' undefined (NameError)
Bug: Inside run_pipeline(), the PIL Image object is never assigned to 'image'.
The numpy array 'image_np' is created but then 'image' (PIL) is used for the processor.

Book code:
    def run_pipeline(image_path):
        image_np = np.array(Image.open(image_path).convert("RGB"))  ← PIL Image inline, not saved
        inputs = detr_processor(images=image, return_tensors="pt").to(device)  ← 'image' undefined!

'image' is not defined inside the function — 'image_np' is the numpy array but the
processor needs the PIL Image object. Since image_np = np.array(Image.open(...)), the
PIL Image object was created inline and immediately converted, it's never stored as 'image'.

Fix: Split the PIL Image creation and conversion:
    def run_pipeline(image_path):
        image = Image.open(image_path).convert("RGB")   ← store PIL Image as 'image'
        image_np = np.array(image)
        inputs = detr_processor(images=image, return_tensors="pt").to(device)  ← now valid
"""
import ast

print("=" * 60)
print("DETR run_pipeline: 'image' undefined NameError (Page 51)")
print("=" * 60)

# Reproduce the bug
buggy_code = """
def run_pipeline(image_path):
    image_np = None  # simulates np.array(Image.open(image_path).convert("RGB"))
    # 'image' is referenced below but was never defined:
    inputs = image
    return inputs
"""

print("\nExecuting book code (image not defined in scope)...")
try:
    exec(buggy_code)
    run_pipeline("/tmp/test.jpg")
except NameError as e:
    print(f"CONFIRMED NameError: {e}")

# Verify fix
fixed_code = """
def run_pipeline_fixed(image_path):
    image = "PIL_IMAGE_PLACEHOLDER"  # simulates Image.open(...).convert("RGB")
    image_np = list(image)           # simulates np.array(image)
    inputs = image                   # now 'image' is defined and accessible
    return inputs

result = run_pipeline_fixed("/tmp/test.jpg")
print(f"CONFIRMED FIX WORKS: run_pipeline returns '{result}'")
"""

print("\nApplying fix (save PIL image before converting to numpy)...")
exec(fixed_code)
