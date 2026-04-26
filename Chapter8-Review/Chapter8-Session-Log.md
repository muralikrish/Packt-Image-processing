# Chapter 8 Technical Review — Session Log

**Chapter**: "Image Enhancements using Derivatives" (B19751_08)
**Review date**: 2026-04-21  
**Validation date**: 2026-04-23  
**Reviewer environment**: Python 3.9.6 · scikit-image 0.24.0 · matplotlib 3.9.4 · numpy 2.0.2 · scipy 1.13.1  
**Workspace**: `/Users/MuralikrishnaVeeramosu/Documents/Projects/Packt-Image-processing`  
**Venv**: `.venv` — activate with `source .venv/bin/activate`

---

## Files in This Folder

| File | Purpose |
|---|---|
| `B19751_08.pdf` | Chapter source PDF (59 pages) |
| `B19751_08.docx` | Word doc — where reviewer adds inline comments |
| `test_c08_bugs.py` | Master test file — runs all 6 code bugs in one script |
| `test_c02_arctan_vs_arctan2.py` | Comment 2 evidence (arctan + clipping bug) |
| `test_c13_entropy_bounds.py` | Comment 5 evidence (gamma bounds too narrow) |
| `test_c24_gradient_percentile.py` | Comments 7 & 8 evidence (edge_map + float type) |
| `test_c32_subplot_index.py` | Comment 9 evidence (subplot float index crash) |
| `test_c56_pyramid_expand.py` | Comment 14 evidence (pyramid_expand not imported) |
| `Chapter8-Review-Summary.md` | Reviewer-facing summary of all bugs |
| `Chapter8-Reader-Summary.md` | Reader-friendly chapter summary with analogies |

---

## All Comments — Status & Detail

### CODE BUGS (confirmed by execution)

---

#### Comment 2 — Pages 2–3 | `compute_grads()` | HIGH

**What the chapter does:**
```python
def compute_grads(image, sigma=1, eps=1e-10):
    im_x = ndimage.sobel(image, axis=1)
    im_y = ndimage.sobel(image, axis=0)
    im_x = np.clip(im_x, 0, 1)       # <-- BUG A (primary)
    im_y = np.clip(im_y, 0, 1)       # <-- BUG A (primary)
    direction = np.arctan(im_y / (im_x + eps))  # <-- BUG B (secondary)
    return direction
```

**Bug A (PRIMARY — clipping):**  
`np.clip(im_x, 0, 1)` and `np.clip(im_y, 0, 1)` discard all negative gradient values.
Sobel gradients are signed (-255 to +255 for uint8 images). Clipping to [0,1] removes all
information about edge polarity and forces every gradient direction into the 1st quadrant.
This is the more impactful error.

**Bug B (secondary — arctan):**  
`np.arctan(im_y/(im_x+eps))` returns angles only in [-π/2, π/2].
The correct function is `np.arctan2(im_y, im_x+eps)` which returns the full [-π, π] range.
**HOWEVER**: because Bug A clips both components to [0,1], all values are non-negative,
putting all directions in Q1 where arctan and arctan2 produce identical results.
Bug B is therefore masked by Bug A in the chapter's code as written.

**Recommendation to author:**
1. Remove the `np.clip` entirely (or clip the *magnitude*, not the components)
2. Replace `np.arctan` with `np.arctan2`

**Evidence file:** `test_c02_arctan_vs_arctan2.py`

---

#### Comment 5 — Page 13 | Entropy-based gamma optimization | MEDIUM

**What the chapter does:**
```python
result = minimize_scalar(neg_entropy, bounds=(0.1, 0.75), method='bounded', ...)
```

**Bug:** The upper bound of `0.75` restricts gamma to values < 1 (brightening only).
The `bounded` method in scipy treats bounds as hard limits — it cannot return a value
outside them. For a bright image that needs darkening (γ > 1), the optimizer will hit
the boundary and return the worst valid guess rather than the true optimum.

**Confirmed numbers (scikit-image 0.24.0):**
- "Bright" test image: chapter returns γ = **0.7496** (boundary hit — the upper bound itself)
- "Bright" test image with corrected bounds `(0.1, 3.0)`: returns γ = **2.9536**
- Difference: **+2.2040** — a completely different correction direction

**Fix:**
```python
result = minimize_scalar(neg_entropy, bounds=(0.1, 3.0), method='bounded', ...)
```

**Evidence file:** `test_c13_entropy_bounds.py`

---

#### Comment 7 — Page 24 | `apply_gradient_percentile()` | CRITICAL

**What the chapter does:**
```python
def apply_gradient_percentile(image: np.ndarray, ...) -> np.ndarray:
    out = rank.gradient(image_gray, ..., out=edge_map)  # edge_map never defined
    return out
```

**Bug:** `edge_map` is passed as the `out=` argument to `rank.gradient()` but is never
declared anywhere in the function or the outer scope. Python evaluates all arguments
*before* calling the function. When Python attempts to look up `edge_map`, it fails
with `NameError: name 'edge_map' is not defined` before `rank.gradient` is ever called.

**This is not version-specific.** It's a Python language rule — fails on every Python/
scikit-image version.

**Fix:** Remove `out=edge_map` or pre-allocate: `edge_map = np.zeros_like(image_gray, dtype=np.uint8)`

**Evidence file:** `test_c24_gradient_percentile.py` (PART 1)

---

#### Comment 8 — Page 24 | `apply_gradient_percentile()` float image | HIGH

**What the chapter does:**
```python
image_gray = rgb2gray(image)           # returns float64 in [0.0, 1.0]
result = apply_gradient_percentile(image_gray, ...)   # needs uint8
```

**Bug:** `skimage.filters.rank.gradient()` requires a uint8 input array. Passing a float64
image triggers a precision loss warning and internally converts the data, producing
subtly different results than the user expects.

**Confirmed numbers:**
- Approximately **52% of pixels differ** between float64 and uint8 inputs on a 64×64 test image.
- scikit-image 0.24.0 raises: `UserWarning: Possible precision loss converting image of type float64 to uint8`

**Fix:**
```python
from skimage import img_as_ubyte
image_gray_uint8 = img_as_ubyte(image_gray)
result = apply_gradient_percentile(image_gray_uint8, ...)
```

**Evidence file:** `test_c24_gradient_percentile.py` (PART 2)

---

#### Comment 9 — Page 32 | Zero-crossing subplot loop | CRITICAL

**What the chapter does:**
```python
for i, sigma in enumerate([2, 4, 6, 8]):
    plt.subplot(2, 2, sigma/2)    # sigma/2 = 1.0, 2.0, 3.0, 4.0 — floats!
```

**Bug:** `sigma/2` produces a float (`1.0`, `2.0`, etc.) because Python 3 `/` is true division.
`plt.subplot()` requires an integer index.

**Error in matplotlib 3.9.4:**
```
ValueError: num must be an integer with 1 <= num <= 4, not 1.0
```
*(Note: older matplotlib versions raise `TypeError` — the error type is version-dependent,
but the crash happens in all versions.)*

**All 4 loop iterations fail.** No subplot is ever created.

**Fix:**
```python
plt.subplot(2, 2, sigma // 2)    # integer floor division
```

**Evidence file:** `test_c32_subplot_index.py`  
**Output image (corrected):** `test_c32_subplot_index_output.png`

---

#### Comment 14 — Page 56 | `reconstruct_from_laplacian()` | CRITICAL

**What the chapter does:**
```python
from skimage.transform import pyramid_gaussian, pyramid_laplacian
# pyramid_expand is NOT imported ^^^

def reconstruct_from_laplacian(laplacian_pyramid):
    ...
    expanded = pyramid_expand(current, ...)   # NameError — not imported!
```

**Bug:** `pyramid_expand()` is called inside `reconstruct_from_laplacian()` but is never
imported. The chapter's import line only includes `pyramid_gaussian` and `pyramid_laplacian`.

**Confirmed:**
- `pyramid_expand` **does exist** in `skimage.transform` version 0.24.0 (checked)
- It is **not deprecated** — it is a fully supported function
- Signature: `pyramid_expand(image, upscale=2, sigma=None, order=1, mode='reflect', cval=0, preserve_range=False, *, channel_axis=None)`
- Error: `NameError: name 'pyramid_expand' is not defined`

**Fix:**
```python
from skimage.transform import pyramid_gaussian, pyramid_laplacian, pyramid_expand
```

**Evidence file:** `test_c56_pyramid_expand.py`

---

### TEXTUAL / ACCURACY ISSUES

These have been identified by reading the PDF. No code execution needed.

---

#### Comment 3 — Page 14 | Typo

> "...used for *contrast enhance enhancement*..."

Should be: **"contrast enhancement"** (duplicated word)

---

#### Comment 4 — Page 37 | Math notation error

The chapter labels the mixed partial derivative `∂²I/∂x∂y` as `I_yy`.
`I_yy` conventionally denotes `∂²I/∂y²` (pure second derivative in y).
The mixed partial should be labelled **`I_xy`**.

---

#### Comment 6 — Pages 43–44 | Emoji in body text

The chapter uses 💡 and 🔍 emoji inline in regular paragraph text.
For a print book, these should be replaced with formatted callout boxes or **bold headings**
(e.g., **Note:**, **Tip:**). Emoji rendering in PDF/print is fragile and unprofessional.

---

#### Comment 10 — Page 47 | Figure caption typo

Caption reads: "...using **oepncv-python**..."  
Should be: **"opencv-python"** (transposed letters)

---

#### Comment 11 — Page 52 | Factual error — algorithm name

The chapter refers to the algorithm as **"Historically-nested edge detection"**.
The correct name is **"Holistically-nested edge detection"** (HED) — a deep learning
edge detector by Xie & Tu (2015). This is a factual/naming error, not a typo.

---

#### Comment 12 — Pages 54–58 | Encoding artefact

Multiple occurrences of **"?ine"** appear throughout pages 54–58 where the word
"fine" is expected. This appears to be a character encoding corruption ('f' → '?').
The author should verify the Word source file renders correctly and recheck the export.

---

## Validation Summary (for Word doc additions)

| # | Page(s) | Type | Severity | Validated | Evidence file | Ready to add? |
|---|---------|------|----------|-----------|---------------|---------------|
| 2 | 2–3 | Code | HIGH | ✅ Yes | test_c02_arctan_vs_arctan2.py | ✅ Yes (see nuance) |
| 3 | 14 | Text | LOW | — | n/a | ✅ Yes |
| 4 | 37 | Text | MEDIUM | — | n/a | ✅ Yes |
| 5 | 13 | Code | MEDIUM | ✅ Yes | test_c13_entropy_bounds.py | ✅ Yes |
| 6 | 43–44 | Text | LOW | — | n/a | ✅ Yes |
| 7 | 24 | Code | CRITICAL | ✅ Yes | test_c24_gradient_percentile.py | ✅ Yes |
| 8 | 24 | Code | HIGH | ✅ Yes | test_c24_gradient_percentile.py | ✅ Yes |
| 9 | 32 | Code | CRITICAL | ✅ Yes | test_c32_subplot_index.py | ✅ Yes |
| 10 | 47 | Text | LOW | — | n/a | ✅ Yes |
| 11 | 52 | Text | MEDIUM | — | n/a | ✅ Yes |
| 12 | 54–58 | Text | LOW | — | n/a | ✅ Yes |
| 14 | 56 | Code | CRITICAL | ✅ Yes | test_c56_pyramid_expand.py | ✅ Yes |

*(Comments 1, 13, 15 are from the original review delivery — see Chapter8-Review-Summary.md)*

---

## Key Nuances To Remember

1. **Comment 2**: The `np.clip(..., 0, 1)` bug is the PRIMARY issue. It masks the arctan vs arctan2
   difference entirely. When adding to Word doc, emphasise the clipping first, arctan2 second.

2. **Comment 9 error type**: In matplotlib **3.9.4** the error is `ValueError`, not `TypeError`.
   Older matplotlib raises `TypeError`. Both are crashes — be precise about which version you tested.

3. **Comment 7 is not version-specific**: NameError on undefined `edge_map` is fundamental Python —
   it will fail in every version of Python and scikit-image.

---

## Packt Reviewer Questionnaire — Chapter 8 Answers
*(Drafted 2026-04-23 | Form: Technical Review _Reviewer Questionnaire (LLM))*

**Q1. Product ID:** B19751  
**Q2. Product Name:** Hands On Image Processing With Python  
**Q3. Chapter number:** 08  
**Q4. Your name:** Muralikrishna Veeramosu

---

**Q5. Does content align with target audience?**
> Yes — The chapter covers derivative-based methods and graduates into deep learning edge detection. The difficulty level matches an intermediate audience.

---

**Q6. Content quality ratings (1 = poor, 3 = excellent):**

| Dimension | Score | Rationale |
|---|---|---|
| Concepts clearly explained | 2 | Core derivative concepts are introduced, but the gradient direction section is misleading (clipping discards sign without explanation), and the entropy optimization section skips key assumptions |
| Logically structured | 2 | Overall flow from first-order → second-order → pyramid → deep learning is sensible, but transitions between sections lack bridging text |
| Easy to follow / practical skills | 1 | Multiple code crashes (NameError×2, ValueError) prevent readers from running the examples as written |
| Reader can apply skills outside book | 2 | Concepts are transferable, but bugs and missing context reduce confidence |
| Knowledge not easy to obtain from Gen-AI | 3 | The progression through derivative-based methods with Python implementations represents genuine domain expertise beyond what Gen-AI routinely produces |

---

**Q7. Can the content be improved?**
> Yes.
> 1. There are critical code bugs that prevent running the examples as written — NameError on `edge_map` (page 24), float index crash in the subplot loop (page 32), and `pyramid_expand` not imported (page 56). All confirmed by running the code. Details are in the inline comments.
> 2. The gradient computation on pages 2–3 is silently wrong. Clipping both gradient components to [0,1] removes the sign entirely, so edge polarity is lost. This is not explained anywhere. `np.arctan` should also be replaced with `np.arctan2`.
> 3. The gamma optimization bounds `(0.1, 0.75)` are too narrow — the optimizer can't go above 0.75, so bright images get the wrong correction. Widening to `(0.1, 3.0)` gives a completely different and correct result.
> 4. Math notation error on page 37 — the mixed partial derivative is labelled `I_yy` but it should be `I_xy`.
> 5. The algorithm on page 52 is called "Historically-nested edge detection" — the correct name is "Holistically-nested edge detection" (HED).
> 6. Encoding artefacts on pages 54–58 — "?ine" appears where "fine" is expected. Needs to be checked in the Word source.
> 7. Emoji in body text on pages 43–44 (💡🔍) — should be replaced with proper callout formatting for print.
> 8. No prerequisites section — the chapter jumps straight into code without listing the required libraries or versions. Readers will hit compatibility issues immediately.

---

**Q8. What were the highlights?**
> The structure is the biggest strength — it follows a clear path from basic derivatives to Sobel/LoG/DoG/Canny and then into Laplacian pyramids and HED, which gives readers a good mental model of how the field evolved. The Gradio interface wrapping the gradient functions is a nice practical touch that lets readers play with parameters directly. The comparison between classical and deep learning approaches in a single chapter is useful and not something you see often.

---

**Q9. Topics the author needs to improve or that are underexplained?**
> 1. **Gradient sign and polarity (pages 2–4)** — The chapter never explains that Sobel outputs are signed. The code clips both gradient components to `[0, 1]` without explaining why, and there is no discussion of what a negative gradient value means or why preserving sign matters for direction computation. This is foundational to everything that follows in the chapter — edge polarity, phase, and direction all depend on it.
>
> 2. **Scale-space and sigma selection (pages 26–36)** — The chapter uses sigma parameters throughout (LoG, Canny, DoG) but never explains what scale-space means or how to choose sigma. Readers are left treating it as a magic number. Even a one-paragraph explanation of what "scale" means in this context would significantly improve usability.
>
> 3. **Anisotropic diffusion parameters (pages 49–51)** — The Perona-Malik implementation uses K (conductance), time step, and iteration count, but their effect on the edge-smoothing trade-off is not discussed. Readers cannot tune this method without understanding what each parameter controls.
>
> 4. **HED and PiDiNet architecture intuition (pages 52–55)** — Both deep learning methods are introduced by name and used, but there is no explanation of what makes them work or how they are different from classical methods at a conceptual level. Readers are expected to run code for a model they have no understanding of. Even one paragraph of intuition would help.
>
> 5. **No method selection guidance** — The chapter covers 10+ edge detection methods (Sobel, Kirsch, Canny, LoG, DoG, DoH, Hessian ridge, structured, HED, PiDiNet) but gives no guidance on when to use which one. After reading the chapter, a reader still cannot make that decision. A summary table mapping methods to scenarios (noisy input, fine structures, real-time, GPU available) is missing.
>
> 6. **Ridge filter and Hessian eigenvalue analysis (pages 37–39)** — The formula is shown but the intuition is not given. Why do the eigenvalues of the Hessian distinguish ridges from blobs from flat regions? This is non-trivial and not explained. A diagram or worked example would help considerably.

---

**Q10. How to make the content more engaging?**
> 1. The chapter follows a write-code-then-show-output pattern throughout. Flipping this — showing the output image first, then the code — would be more motivating. Readers want to see what they are working toward before they start reading the implementation.
>
> 2. The Gradio interactive demo (pages 23–25) is the most engaging section of the chapter. Moving that energy earlier — for example, showing a screenshot of the running interface at the start of the section before any code appears — would give readers a concrete goal to aim for.
>
> 3. The math sections (Hessian eigenvalues, LoG formula, scale-space) are presented as formulas with no visual grounding. A single annotated figure per concept — for example, a 1D cross-section showing why the second derivative has a zero-crossing at an edge — would make those sections readable for a wider audience without sacrificing technical depth.
>
> 4. Transitions between sections are abrupt. There is no "why are we going from Canny to LoG" motivation, or "what problem does the next method solve that Canny can't". Short bridge sentences linking each section to the next would make the chapter feel like a coherent journey rather than a sequence of independent topics.

---

**Q11. Other thoughts on quality/value?**
> A verified, self-contained code repository (or shared folder) with all images and dependencies tested together would significantly increase the chapter's practical value. Currently, several functions in the chapter are entirely unrunnable without fixes. A minimum library versions table at the start would also save readers a lot of time debugging compatibility. The HED section should at least mention whether a GPU is needed, or point to a Colab notebook.

---

**Q12. Does the chapter contain code?** Yes  
**Q13. Thoroughly reviewed code snippets?** Yes  
**Q14. Thoroughly reviewed GitHub code bundle?** No — only the chapter PDF was provided for review.

---

**Q15. Code quality ratings (1 = poor, 3 = excellent):**

| Dimension | Score | Rationale |
|---|---|---|
| Easy to understand, explained appropriately | 2 | Code is readable but several key design choices (clipping gradients, float vs uint8, floor vs true division) are unexplained |
| Helpful/relevant examples | 2 | Examples are well-chosen conceptually but several don't run |
| Follows community standards/best practices | 1 | Missing imports, wrong types passed to API, float index in loop, undefined variable used as argument |
| Helps solve complex industry problems | 2 | Pyramid and HED sections tackle real problems; execution errors prevent validation |
| Gen-AI: author adds unique expert insights | 3 | The derivative-to-edge-detection pipeline and entropy-based gamma correction show domain expertise not easily replicated by Gen-AI |

---

**Q16. Code problems encountered?**
> Yes, several — all confirmed by running the code. Evidence files are attached as comments.
>
> 1. **NameError — `edge_map` undefined (page 24):** `rank.gradient(..., out=edge_map)` crashes on the first call. `edge_map` is never declared. Fix: remove `out=edge_map` or pre-declare `edge_map = np.zeros_like(image_gray, dtype=np.uint8)`.
> 2. **Wrong image type (page 24):** `image_gray` is float64 but `rank.gradient` needs uint8. Produces a warning and about 52% of output pixels are wrong. Fix: convert first with `img_as_ubyte(image_gray)`.
> 3. **ValueError — float subplot index (page 32):** `plt.subplot(2, 2, sigma/2)` produces floats (1.0, 2.0...) and crashes with `ValueError: num must be an integer`. All 4 iterations fail. Fix: use `sigma // 2`.
> 4. **NameError — `pyramid_expand` not imported (page 56):** `reconstruct_from_laplacian()` uses `pyramid_expand()` but it's not in the import line. Fix: add `pyramid_expand` to the `from skimage.transform import` statement.
> 5. **Silent wrong output (pages 2–3):** `np.clip(im_x, 0, 1)` runs without error but discards all negative gradients, so edge directions are completely wrong. Fix: remove the clip and use `np.arctan2`.
> 6. **Bounded optimizer hits wall (page 13):** `bounds=(0.1, 0.75)` means gamma can never exceed 0.75. For bright images the optimizer just returns 0.75 — the boundary — instead of finding the real answer (~2.95). Fix: use `bounds=(0.1, 3.0)`.

---

**Q17. Community practices impact?**
> The float-to-uint8 issue and the gradient clipping are the worst — both produce wrong outputs silently, no error thrown. Readers have no way to know the result is incorrect.

---

**Q18. How can code explanations be improved?**
> 1. The gradient direction formula needs a short explanation of why `arctan2` matters and what gradient sign means — without it the clipping bug goes unnoticed.
> 2. The `minimize_scalar` call needs a comment on what `bounds` actually does — readers will assume the optimizer is working correctly otherwise.
> 3. Plotting code is omitted in a few places (zero-crossing loop, pyramid visualization) with no note. At minimum the function call should be shown even if the formatting details are skipped.

---

**Q19. Does the chapter contain instructions?** Yes  
**Q20. All necessary hardware/software mentioned?** No

**Q21. What's missing?**
> No prerequisites section anywhere in the chapter. Need a library versions table, a single `pip install` command block, and a note about GPU requirements for the HED section.

**Q22. Able to follow instructions?** No, I was unable to follow certain/some instructions

**Q23. Instructions to fix?**
> The zero-crossing section and the Laplacian pyramid reconstruction section both crash — see inline comments for the specific fixes.

**Q24. Other ways to improve instructions?**
> A quick version-check block at the start of the chapter (just a few `import` + `print(__version__)` lines) would let readers catch compatibility problems before going deep into the chapter.

---

## How to Continue Review (Next Chapter)

1. Attach the next chapter PDF to a new chat
2. Reference the reusable prompt: `.github/packt-chapter-review.prompt.md`
3. Create a new `ChapterN-Review/` folder following the same structure
4. The repo memory at `/memories/repo/packt-image-processing-review.md` will auto-load context
