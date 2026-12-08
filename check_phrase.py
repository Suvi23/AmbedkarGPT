# check_phrase.py
import sys

import pymupdf

import config

phrase = sys.argv[1].lower()
pdf = pymupdf.open(config.PDF_PATH)

found = []
for page in pdf:
    if phrase in page.get_text().lower():
        found.append(page.number + 1)

pdf.close()
print(f"'{phrase}' appears on {len(found)} pages: {found}")