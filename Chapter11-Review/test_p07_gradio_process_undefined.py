"""
Chapter 11 – Bug: Gradio Interface fn=process — 'process' function is undefined (Page 8)

The Gradio app is created with fn=process:

    demo = gr.Interface(fn=process,
                        inputs=[gr.Image(type="pil"), gr.Textbox(...)],
                        outputs=[gr.Image(...), gr.Image(...)],
                        ...)

But the function 'process' is never defined anywhere in the code.
The helper functions defined are 'segment_with_clipseg' and 'create_overlay'.

Python will raise a NameError when the Interface is instantiated.

FIX: Define a 'process' wrapper before the gr.Interface call:

    def process(image_pil, text):
        mask = segment_with_clipseg(image_pil, text)
        image_np = np.array(image_pil)
        overlay = create_overlay(image_np, mask)
        return mask, overlay
"""

import numpy as np

# Stub functions matching the book code
def segment_with_clipseg(image_pil, text):
    return np.zeros((100, 100), dtype=np.uint8)

def create_overlay(image_np, mask):
    return image_np.copy()

# Simulate: book creates gr.Interface(fn=process, ...)
# 'process' is never defined — reproduce the NameError without importing gradio
try:
    fn = process   # NameError: name 'process' is not defined
    print("UNEXPECTED: No error raised")
except NameError as e:
    print(f"BUG CONFIRMED (Page 8): NameError – {e}")
    print("FIX: Add before gr.Interface(...):")
    print("  def process(image_pil, text):")
    print("      mask = segment_with_clipseg(image_pil, text)")
    print("      image_np = np.array(image_pil)")
    print("      overlay = create_overlay(image_np, mask)")
    print("      return mask, overlay")
