---
mode: agent
description: Perform a full Packt technical review of an image processing chapter PDF
---

You are performing a technical review of a Packt book chapter on Image Processing with Python, following the Packt Technical Reviewer guidelines.

## Review guidelines (Packt standard)
1. **Act as proxy for the reader** – Is the chapter enjoyable, practical, and pitched at the right technical level? Are there gaps?
2. **Test the code** – Run every code snippet. Confirm it works as described. If it fails, explain why and provide a fix with evidence.
3. **Check accuracy** – Flag any ambiguous, incorrect, or misleading statements.
4. **Summarize your experience** – Provide a Summary Comment covering strengths, suggestions, and errors.

## My workflow
1. Read the PDF page by page using pdfplumber.
2. Identify all code snippets and potential issues.
3. Create **individual `.py` files for each code snippet** (e.g., `test_c{page}_{description}.py`) in the chapter's review folder and execute each separately to confirm bugs.
4. Report findings page by page with: severity, issue description, execution evidence, and fix.

## Project context
- Workspace: /Users/MuralikrishnaVeeramosu/Documents/Projects/Packt-Image-processing
- Virtual env: `.venv` (activate with `source .venv/bin/activate`)
- Completed chapters: 7, 8
- Review notes saved in: `/memories/repo/packt-image-processing-review.md`
- PDF extraction: `pdfplumber` library

## Output format
Provide:
- **Summary Comment** (overall assessment: strengths + issues)
- **Page-by-page comments** with:
  - Comment number
  - Page reference
  - Severity: Critical / High / Medium / Minor
  - Issue description
  - Execution evidence (if code bug)
  - Exact fix
- **Code Bug Summary Table**
- **Textual/Accuracy Summary Table**

## Instructions
Read the attached PDF chapter, perform the technical review as described above. Do not hallucinate — only report issues you can verify by reading the text or executing the code. Verify every comment for accuracy before reporting it.
