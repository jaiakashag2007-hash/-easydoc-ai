import os

import fitz
from PIL import Image
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing from .env")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"


def extract_page_text_with_ocr(image):

    prompt = """
Extract all readable text from this government notification page.

Instructions:
- Preserve the original language.
- Preserve dates, amounts and headings.
- Do not summarize.
- Do not translate.
- Do not invent missing information.
- Return only the extracted text.
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=[prompt, image]
    )

    return response.text or ""


def extract_text_from_image_file(image_path):

    with Image.open(image_path) as source_image:
        image = source_image.convert("RGB")

    return extract_page_text_with_ocr(image)


def extract_text_from_pdf(pdf_path):

    document = fitz.open(pdf_path)
    extracted_pages = []

    try:

        for page_number, page in enumerate(document, start=1):

            text = page.get_text("text").strip()

            if len(text) < 20:

                pix = page.get_pixmap(
                    matrix=fitz.Matrix(2, 2),
                    alpha=False
                )

                image = Image.frombytes(
                    "RGB",
                    [pix.width, pix.height],
                    pix.samples
                )

                text = extract_page_text_with_ocr(image)

            extracted_pages.append({
                "page": page_number,
                "text": text
            })

    finally:
        document.close()

    return extracted_pages


def extract_text_from_image(image_path):

    text = extract_text_from_image_file(image_path)

    return [{
        "page": 1,
        "text": text
    }]


def get_document_text(pages):

    parts = []

    for page in pages:
        parts.append(
            f"[PAGE {page['page']}]\n{page['text']}"
        )

    return "\n\n".join(parts).strip()