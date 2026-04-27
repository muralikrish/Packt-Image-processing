"""
Chapter 9 - Page 14: Tikhonov Regularization - fftshift vs ifftshift
Tests whether using fftshift (as in book) vs ifftshift produces different results.

The book uses:
    psf_padded[:psf.shape[0], :psf.shape[1]] = psf
    psf_padded = fftshift(psf_padded)   # BUG: should be ifftshift
    H = fft2(psf_padded)

CORRECT approach: PSF placed at top-left corner should use ifftshift to move
the center to (0,0) position for FFT.  fftshift instead moves the energy *away*
from the origin, introducing a phase shift proportional to the PSF center location.
"""
import numpy as np
from numpy.fft import fft2, ifft2, fftshift, ifftshift
from scipy.signal import convolve2d as conv2
from skimage import color, data, img_as_float
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt

# ── Reproduce the book's setup ────────────────────────────────────────────────
im = color.rgb2gray(img_as_float(data.astronaut()))
im = im[50:300, 150:400]  # 250x250 crop

n = 15
psf = np.ones((n, n)) / n ** 2
blurred = conv2(im, psf, 'same')

np.random.seed(0)
noisy = blurred + 0.05 * np.random.standard_normal(blurred.shape)

lam = 0.01

# ── Helper: Tikhonov with BOOK's fftshift (BUGGY) ─────────────────────────────
def tikhonov_restore_book(noisy, psf, lam=0.01):
    """Book version: uses fftshift (WRONG)."""
    psf_padded = np.zeros_like(noisy)
    psf_padded[:psf.shape[0], :psf.shape[1]] = psf
    psf_padded = fftshift(psf_padded)          # <-- BOOK uses fftshift
    H = fft2(psf_padded)
    G = fft2(noisy)
    H_conj = np.conj(H)
    F_hat = (H_conj / (np.abs(H) ** 2 + lam)) * G
    f_hat = np.real(ifft2(F_hat))
    return np.clip(f_hat, 0, 1)

# ── Helper: Tikhonov with CORRECT ifftshift ───────────────────────────────────
def tikhonov_restore_correct(noisy, psf, lam=0.01):
    """Correct version: uses ifftshift to place PSF center at origin."""
    psf_padded = np.zeros_like(noisy)
    psf_padded[:psf.shape[0], :psf.shape[1]] = psf
    psf_padded_shifted = ifftshift(psf_padded)  # <-- CORRECT: move center to (0,0)
    H = fft2(psf_padded_shifted)
    G = fft2(noisy)
    H_conj = np.conj(H)
    F_hat = (H_conj / (np.abs(H) ** 2 + lam)) * G
    f_hat = np.real(ifft2(F_hat))
    return np.clip(f_hat, 0, 1)


# ── CORRECT Tikhonov using np.roll to put PSF center at (0,0) ─────────────────
def tikhonov_restore_roll(noisy, psf, lam=0.01):
    """Truly correct: roll PSF so its center is at (0,0) for FFT convolution."""
    psf_padded = np.zeros_like(noisy)
    psf_padded[:psf.shape[0], :psf.shape[1]] = psf
    # Center of PSF within top-left block is at (n//2, n//2); move to (0,0)
    shifted = np.roll(np.roll(psf_padded, -psf.shape[0] // 2, 0), -psf.shape[1] // 2, 1)
    H = fft2(shifted)
    G = fft2(noisy)
    H_conj = np.conj(H)
    F_hat = (H_conj / (np.abs(H) ** 2 + lam)) * G
    f_hat = np.real(ifft2(F_hat))
    return np.clip(f_hat, 0, 1)


book_result = tikhonov_restore_book(noisy, psf, lam)
correct_ifftshift = tikhonov_restore_correct(noisy, psf, lam)
correct_roll = tikhonov_restore_roll(noisy, psf, lam)

# ── Compare ───────────────────────────────────────────────────────────────────
def psnr(ground, est):
    mse = np.mean((ground - est) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * np.log10(1.0 / mse)

psnr_book = psnr(im, book_result)
psnr_ifftshift = psnr(im, correct_ifftshift)
psnr_roll = psnr(im, correct_roll)
psnr_noisy = psnr(im, noisy)

print("=" * 60)
print("Tikhonov Regularization: PSF Alignment Bug (Page 14)")
print("=" * 60)
print(f"  PSNR of noisy input:                     {psnr_noisy:.2f} dB")
print(f"  PSNR book (fftshift):                    {psnr_book:.2f} dB")
print(f"  PSNR with ifftshift:                     {psnr_ifftshift:.2f} dB")
print(f"  PSNR correct (np.roll PSF center to (0,0)): {psnr_roll:.2f} dB")
print()

max_diff_fshift_ifshift = np.max(np.abs(book_result - correct_ifftshift))
print(f"  Max pixel diff (fftshift vs ifftshift):  {max_diff_fshift_ifshift:.8f}")
print(f"  (For even-dimension images, fftshift ≡ ifftshift — shifts are identical mod N)")
print()

if psnr_book < psnr_noisy:
    print("  CONFIRMED BUG: Book's Tikhonov code DEGRADES image below noisy input PSNR.")
    print(f"  Restoration PSNR ({psnr_book:.2f} dB) < Noisy PSNR ({psnr_noisy:.2f} dB)")
    print()
    print("  ROOT CAUSE: The PSF is placed at psf_padded[0:n, 0:n] (PSF center at (7,7))")
    print("  Book applies fftshift, moving it to (~132,132) — FAR from (0,0).")
    print("  For FFT convolution theorem, PSF center MUST be at (0,0) in the padded array.")
    print("  Neither fftshift nor ifftshift achieves this; np.roll by (-n//2, -n//2) is correct.")

if psnr_roll > psnr_noisy:
    print(f"\n  Corrected code (np.roll): PSNR = {psnr_roll:.2f} dB > noisy {psnr_noisy:.2f} dB ✓")
    print("  Proper PSF alignment restores the image to above-noisy quality.")

print()
print("CONCLUSION:")
print("  The book code uses fftshift on a zero-padded PSF (PSF at top-left corner).")
print("  For even-dimension images, fftshift ≡ ifftshift, so changing one to the other")
print("  makes NO difference. Both are wrong for the same reason:")
print("  Neither moves the PSF center to position (0,0) as required by FFT convolution.")
print()
print("FIX:")
print("  Replace:")
print("    psf_padded[:psf.shape[0], :psf.shape[1]] = psf")
print("    psf_padded = fftshift(psf_padded)")
print("    H = fft2(psf_padded)")
print("  With:")
print("    psf_padded[:psf.shape[0], :psf.shape[1]] = psf")
print("    H = fft2(np.roll(np.roll(psf_padded, -psf.shape[0]//2, 0), -psf.shape[1]//2, 1))")

# Save comparison figure
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(im, cmap='gray', vmin=0, vmax=1)
axes[0].set_title(f'Ground Truth')
axes[1].imshow(noisy, cmap='gray', vmin=0, vmax=1)
axes[1].set_title(f'Noisy\nPSNR={psnr_noisy:.1f}dB')
axes[2].imshow(book_result, cmap='gray', vmin=0, vmax=1)
axes[2].set_title(f'Book (fftshift) BUGGY\nPSNR={psnr_book:.1f}dB')
axes[3].imshow(correct_roll, cmap='gray', vmin=0, vmax=1)
axes[3].set_title(f'Correct (np.roll)\nPSNR={psnr_roll:.1f}dB')
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('Chapter9-Review/fig_p14_tikhonov_fftshift_bug.png', dpi=100)
print("\nFigure saved: Chapter9-Review/fig_p14_tikhonov_fftshift_bug.png")
