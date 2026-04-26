from skimage.io import imread
from skimage.util import img_as_float
import matplotlib.pyplot as plt

im = img_as_float(imread('mac-book.png')) 
γ = 2.5 
im_trans = im**γ 

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(im)
axes[0].set_title('Original')
axes[0].axis('off')
axes[1].imshow(im_trans)
axes[1].set_title(f'Gamma Corrected (γ={γ})')
axes[1].axis('off')
plt.tight_layout()
plt.show()
