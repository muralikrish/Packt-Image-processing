"""
Chapter 11 – Bug: Variable name mismatch: CLIPSeg model loaded as 'processor'/'model'
but referenced inside segment_with_clipseg() as 'clipseg_processor'/'clipseg_model'
(Pages 6–8)

Page 6 loads the model with:
    processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
    model     = CLIPSegForImageSegmentation.from_pretrained(...).to(device)

But on pages 7–8, the helper function references different names:
    def segment_with_clipseg(image_pil, text):
        inputs = clipseg_processor(                # NameError: 'clipseg_processor' not defined
            text=[text], images=[image_pil], ...)
        with torch.no_grad():
            outputs = clipseg_model(**inputs)      # NameError: 'clipseg_model' not defined

'clipseg_processor' and 'clipseg_model' are never assigned anywhere.

FIX: Use consistent names — either rename the global variables to include the
'clipseg_' prefix when loading them:

    clipseg_processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
    clipseg_model     = CLIPSegForImageSegmentation.from_pretrained(...).to(device)

OR update the function body to use the names that were actually defined:

    inputs = processor(...)
    outputs = model(**inputs)
"""

# Simulate the book code — define with 'processor' / 'model' (as on page 6)
processor = object()   # stand-in
model     = object()

# But the function body uses 'clipseg_processor' and 'clipseg_model'
def segment_with_clipseg(image_pil, text):
    inputs = clipseg_processor(image_pil)     # uses undefined name
    outputs = clipseg_model(inputs)
    return outputs

try:
    result = segment_with_clipseg("fake_image", "car")
    print("UNEXPECTED: No error raised")
except NameError as e:
    print(f"BUG CONFIRMED (Pages 6–8): NameError – {e}")
    print("FIX: Rename at load time:")
    print("  clipseg_processor = CLIPSegProcessor.from_pretrained(...)")
    print("  clipseg_model     = CLIPSegForImageSegmentation.from_pretrained(...)")
