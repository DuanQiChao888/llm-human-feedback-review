"""Crop the licensed Table 1 as published, with no text or line redrawing."""
from pathlib import Path
import csv
import hashlib

import pypdfium2 as pdfium
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Bounds in PDF points measured from the top left of the original Letter page.
BOUNDING_BOX = (129, 98, 466, 214)
PAGE = 6
SCALE = 6


def main():
    with (ROOT / "literature/papers.csv").open(encoding="utf-8-sig") as f:
        entry=next(r for r in csv.DictReader(f) if r["key"]=="lee2024rlaif")
    source=ROOT/".cache/papers/17-lee2024rlaif.pdf"
    if hashlib.sha256(source.read_bytes()).hexdigest()!=entry["sha256"]:
        raise ValueError("Download the pinned paper using literature/fetch_papers.py 17")
    document=pdfium.PdfDocument(source)
    page=document[PAGE-1]
    image=page.render(scale=SCALE).to_pil().crop(tuple(v*SCALE for v in BOUNDING_BOX)).convert("RGB")
    img=HERE/"lee_original.png"
    image.save(img,dpi=(72*SCALE,72*SCALE))
    x0,y0,x1,y1=BOUNDING_BOX
    w,h=x1-x0,y1-y0
    out=canvas.Canvas(str(HERE/"lee_original.pdf"),pagesize=(w,h),invariant=1)
    out.setTitle("RLAIF vs. RLHF — Table 1")
    out.setAuthor("Harrison Lee et al.")
    out.setSubject("Cropped from arXiv:2309.00267v3, p. 6. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/")
    out.drawImage(str(img),0,0,w,h)
    out.save()


if __name__=="__main__":
    main()

