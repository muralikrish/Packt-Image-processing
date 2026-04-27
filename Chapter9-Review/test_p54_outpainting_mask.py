"""
Chapter 9 - Pages 54-55: Outpainting mask convention is INVERTED

The book comments (page 54-55):
    # White = keep (original image), Black = generate (new regions)
    mask = Image.new("L", (new_width, new_height), 0)      # fill black
    mask.paste(255, orig_box)                               # paste white on original area

Then passes this mask to StableDiffusionInpaintPipeline.

HOWEVER, StableDiffusionInpaintPipeline convention (per Hugging Face docs):
    White (255) = region to INPAINT (replace/generate)
    Black (0)   = region to KEEP unchanged

So the code is BACKWARDS:
  - Original image pixels are marked WHITE → pipeline will REPLACE them
  - New padding pixels are marked BLACK → pipeline will KEEP them (as black)
This is the exact OPPOSITE of outpainting.

The correct mask for outpainting should be:
    White (255) in the padding regions (= generate new content there)
    Black (0)   in the original image region (= keep it unchanged)
"""
import numpy as np
from PIL import Image

print("=" * 60)
print("Outpainting Mask Convention Bug (Pages 54-55)")
print("=" * 60)

# ── Reproduce book's mask creation ────────────────────────────────────────────
input_width, input_height = 512, 512
expand_pixels = 128
new_width = input_width
new_height = input_height + 2 * expand_pixels   # 768

# Book's mask (BUGGY):
mask_book = Image.new("L", (new_width, new_height), 0)  # fill with black
orig_box = (0, expand_pixels, input_width, expand_pixels + input_height)
mask_book.paste(255, orig_box)  # white = original image area

mask_book_arr = np.array(mask_book)

print(f"\n  Canvas size: {new_width} x {new_height}")
print(f"  Original image placed at rows [{expand_pixels}:{expand_pixels + input_height}]")
print(f"  Padding regions: rows [0:{expand_pixels}] and [{expand_pixels + input_height}:{new_height}]")

# Analyze the book mask
top_pad_white = np.mean(mask_book_arr[:expand_pixels, :]) / 255
orig_white = np.mean(mask_book_arr[expand_pixels:expand_pixels + input_height, :]) / 255
bot_pad_white = np.mean(mask_book_arr[expand_pixels + input_height:, :]) / 255

print(f"\n  Book mask pixel values:")
print(f"    Top padding region:    avg={top_pad_white:.2f} (0=black, 1=white) → {'WHITE=GENERATE' if top_pad_white>0.5 else 'BLACK=KEEP'}")
print(f"    Original image region: avg={orig_white:.2f}                       → {'WHITE=GENERATE' if orig_white>0.5 else 'BLACK=KEEP'}")
print(f"    Bottom padding region: avg={bot_pad_white:.2f}                    → {'WHITE=GENERATE' if bot_pad_white>0.5 else 'BLACK=KEEP'}")
print()
print(f"  Book comment says: 'White = keep, Black = generate'")
print(f"  SD InpaintPipeline says: White = INPAINT (generate), Black = KEEP")
print()
print(f"  CONFIRMED BUG: The comment is wrong AND the mask is inverted!")
print(f"  - Original image region = WHITE → pipeline will REPLACE it (not keep it)")
print(f"  - Padding region = BLACK → pipeline will KEEP it (not generate there)")
print(f"  This produces outpainting ON THE WRONG REGION.")

# ── Show the correct mask ──────────────────────────────────────────────────────
mask_correct = Image.new("L", (new_width, new_height), 255)  # fill with white (= generate)
mask_correct.paste(0, orig_box)  # black on original image area (= keep)

mask_correct_arr = np.array(mask_correct)
top_correct = np.mean(mask_correct_arr[:expand_pixels, :]) / 255
orig_correct = np.mean(mask_correct_arr[expand_pixels:expand_pixels + input_height, :]) / 255

print(f"\n  Correct mask pixel values:")
print(f"    Top padding region:    avg={top_correct:.2f} → WHITE=GENERATE ✓")
print(f"    Original image region: avg={orig_correct:.2f} → BLACK=KEEP ✓")

print()
print("FIX:")
print("  Change:")
print("    mask = Image.new('L', (new_width, new_height), 0)   # all black")
print("    mask.paste(255, orig_box)                            # white = original (WRONG)")
print()
print("  To:")
print("    mask = Image.new('L', (new_width, new_height), 255)  # all white (= generate)")
print("    mask.paste(0, orig_box)                               # black = keep original")
print()
print("  Also fix the comment:")
print("    # White = generate (inpaint), Black = keep original")
