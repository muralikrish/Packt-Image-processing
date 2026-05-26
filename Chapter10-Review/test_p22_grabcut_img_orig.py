"""
Chapter 10 - Page 22: GrabCut segmentation
Bug: 'img_orig' is used in cv2.rectangle() and plt.imshow() but is NEVER defined.
After cv2.grabCut(), the code overwrites 'img' with the masked result:
    img = img * mask2[:,:,np.newaxis]
'img_orig' should have been a copy saved before this overwrite.

Book code:
    img = cv2.imread('images/dalhia.jpg')
    ...
    cv2.rectangle(img_orig, rect[:2], rect[-2:], (255,0,0), 2)   ← img_orig undefined
    img = img * mask2[:,:,np.newaxis]
    plt.imshow(np.hstack((cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB), ...)))

Fix: Add 'img_orig = img.copy()' right after loading the image:
    img = cv2.imread('images/dalhia.jpg')
    img_orig = img.copy()   ← ADD THIS
    ...
"""
import ast

print("=" * 60)
print("GrabCut: img_orig undefined (Page 22)")
print("=" * 60)

# Simulate the book's code snippet (without cv2 calls to avoid needing files)
book_code = """
import numpy as np
img_shape = (480, 640, 3)
mask = np.zeros(img_shape[:2], dtype='uint8')
mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
# img_orig used below but never defined:
print(img_orig)
"""

print("\nExecuting book code (img_orig not defined)...")
try:
    exec(book_code)
    print("No error (unexpected)")
except NameError as e:
    print(f"CONFIRMED NameError: {e}")

# Verify fix
fixed_code = """
import numpy as np
img_shape = (480, 640, 3)
img = np.zeros(img_shape, dtype='uint8')  # simulates cv2.imread
img_orig = img.copy()                      # FIX: save original
mask = np.zeros(img_shape[:2], dtype='uint8')
mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
# Now img_orig is defined:
print(f"img_orig shape: {img_orig.shape}, dtype: {img_orig.dtype}")
img = img * mask2[:,:,np.newaxis]
print("CONFIRMED FIX WORKS: img_orig is available after img is overwritten")
"""

print("\nApplying fix (img_orig = img.copy() added)...")
exec(fixed_code)
