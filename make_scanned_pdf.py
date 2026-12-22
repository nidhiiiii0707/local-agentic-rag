"""Create test_scanned.pdf: test_table.pdf as a "scan" with no text layer.

Each page is rendered to a grayscale image and the images are stitched back
into a PDF, the same thing a scanner or "print to image" produces. pdfplumber
finds no text in it, so only OCR can read it.
Run: python make_scanned_pdf.py
"""
import pdfplumber

DPI = 150  # a typical office-scanner setting

with pdfplumber.open("test_table.pdf") as pdf:
    pages = [p.to_image(resolution=DPI).original.convert("L") for p in pdf.pages]

pages[0].save("test_scanned.pdf", save_all=True, append_images=pages[1:], resolution=DPI)
print(f"Wrote test_scanned.pdf ({len(pages)} image-only pages)")
