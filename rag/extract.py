"""
Step 1 of ingestion: get the text out of each file, one page at a time.

For every PDF page we decide between two routes:
  - the page has real text  -> read it directly (fast and exact)
  - the page is a picture   -> run Tesseract OCR on it
PNG and JPEG files always go to OCR.
"""
import io
import re
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

from . import config

pymupdf.TOOLS.mupdf_display_errors(False)  # hide harmless warnings from slightly broken PDFs
SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg"}

# In many Indian annual reports the rupee symbol comes out as H, ` or C,
# e.g. "(H in Million)". We fix it ONLY when it is right before a unit word,
# because replacing every H or C in the document would destroy normal text.
RUPEE_IN_BRACKETS = re.compile(r"\(\s*[H`C]\s+in\b")
RUPEE_BEFORE_UNIT = re.compile(
    r"(?<![A-Za-z])[H`C](?=\s*(?:in\s+)?(?:lakhs?|crores?|millions?|mn|cr)\b)", re.I
)


def clean(text):
    text = RUPEE_IN_BRACKETS.sub("(₹ in", text)
    text = RUPEE_BEFORE_UNIT.sub("₹", text)
    return text.replace("\x00", "")


def words_to_lines(words):
    """
    Rebuild the lines of a page from the position of each word.

    A PDF does not store "rows". It stores words with coordinates, sometimes in a
    strange order, so reading it naively can separate "Total Liabilities" from its
    number. Here we group words at the same height into a row, then sort each row
    from left to right.

    Each word from PyMuPDF looks like (x0, y0, x1, y1, text, ...).
    """
    # Sort top to bottom (by the vertical middle of the word), then left to right.
    words = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))

    # 1. Group words into rows.
    rows = []
    current_row = []
    row_y = None
    for word in words:
        middle = (word[1] + word[3]) / 2
        height = word[3] - word[1]
        # If this word is more than ~half a line lower, a new row has started.
        if current_row and abs(middle - row_y) > 0.45 * height:
            rows.append(current_row)
            current_row = []
        if not current_row:
            row_y = middle
        current_row.append(word)
    if current_row:
        rows.append(current_row)

    # 2. Turn each row into a line of text.
    lines = []
    for row in rows:
        row.sort(key=lambda w: w[0])
        line = ""
        previous = None
        for word in row:
            if previous is not None:
                gap = word[0] - previous[2]
                height = word[3] - word[1]
                # A wide gap is most likely a column boundary in a table.
                line += " | " if gap > 1.2 * height else " "
            line += word[4]
            previous = word
        lines.append(line)

    return "\n".join(lines)


def is_spread(page, words):
    """
    Are there two report pages side by side on this one PDF page?

    Signs of that: the page is landscape, almost no word crosses the vertical
    centre line, and there is a fair amount of text on both sides.
    """
    width, height = page.rect.width, page.rect.height
    if width < 1.2 * height or len(words) < 80:
        return False

    middle = width / 2
    crossing = sum(1 for w in words if w[0] < middle - 2 and w[2] > middle + 2)
    on_the_left = sum(1 for w in words if w[2] <= middle)
    return crossing <= 0.01 * len(words) and 0.1 < on_the_left / len(words) < 0.9


def image_cover(page):
    """What fraction of the page is covered by images."""
    area = sum(abs(pymupdf.Rect(i["bbox"]) & page.rect) for i in page.get_image_info())
    return area / abs(page.rect)


def ocr_image(image):
    # psm 6 = treat the image as one block of text, which works well for tables.
    return pytesseract.image_to_string(image, config="--psm 6 -c preserve_interword_spaces=1")


def read_page(page):
    """Return (text, how it was read) for one PDF page, or None if the page is blank."""
    words = page.get_text("words")
    characters = sum(len(w[4]) for w in words)

    if characters < config.MIN_TEXT_CHARS:
        if image_cover(page) >= config.MIN_IMAGE_COVER:
            # Little text + big image = a scanned page. Render it and OCR it.
            picture = page.get_pixmap(dpi=config.OCR_DPI)
            return ocr_image(Image.open(io.BytesIO(picture.tobytes("png")))), "ocr"
        if not words:
            return None  # nothing on the page at all
        return words_to_lines(words), "text"  # just a short page, like a section title

    if is_spread(page, words):
        # Read the left page completely first, then the right one.
        middle = page.rect.width / 2
        left = [w for w in words if (w[0] + w[2]) / 2 < middle]
        right = [w for w in words if (w[0] + w[2]) / 2 >= middle]
        return words_to_lines(left) + "\n\n" + words_to_lines(right), "text"

    return words_to_lines(words), "text"


def extract_file(path, page_range=None):
    """Yield one dictionary per page. Page numbers start at 1."""
    path = Path(path)

    # An image file is a single page.
    if path.suffix.lower() != ".pdf":
        with Image.open(path) as image:
            text = clean(ocr_image(image.convert("RGB")))
        yield {"source_document": path.name, "page_number": 1, "document_type": "ocr", "text": text}
        return

    with pymupdf.open(path) as document:
        for number, page in enumerate(document, start=1):
            if page_range and not page_range[0] <= number <= page_range[1]:
                continue
            try:
                result = read_page(page)
            except Exception as error:
                # One bad page should not throw away a 600-page report.
                print(f"  ! {path.name} p.{number}: {type(error).__name__}: {error}")
                continue

            if result is None:
                continue
            text, how = result
            if text.strip():
                yield {"source_document": path.name, "page_number": number,
                       "document_type": how, "text": clean(text)}
