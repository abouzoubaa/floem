"""
Gemini OCR script for Moroccan birth certificate.
Extracts printed and handwritten Arabic and French text using Gemini Vision API.

Usage:
    python3 gemini_ocr.py <image_path>
    python3 gemini_ocr.py <image_url>
"""

import json
import sys
import base64
import urllib.request
import os
import tempfile
from google import genai
from google.genai import types

API_KEY = "AIzaSyAixwk7zOJ4sPOxHQsvOvTxelf1gk_aI5E"

PROMPT = """Extract printed and handwritten Arabic and French text from this Moroccan birth certificate.
This is a FULL PAGE image (I0) containing the act body, the margin identification, AND 2 mentions (marginal notes).
do not interpret words, extract them as they are written.
THE GOLDEN RULE (CRITICAL)
The document is written in Colloquial/Vernacular Arabic. It intentionally drops definite articles (like "ال") and uses non-standard numbering words (like "رابع" instead of "الرابع").
If the image says "عشرين", write "عشرين" (NOT "العشرين").
If the image says "رابع", write "رابع" (NOT "الحادي" or "احد" or "واحد" or "إحدى").
Write exactly what you see.
Output only raw text in JSON :
{
"margin_act_type_number": "",
"margin_identification": [],
"margin_mention": [
  {
    "mention_1": {
      "text": "",
      "officer_signature": "boolean"
    }
  }
],
"act_body": {
  "text": [],
  "officer_signature": "boolean",
  "officer_stamp": "boolean",
  "declarant_signature": "boolean"
}
}"""


def load_image(source):
    """Load image from file path or URL."""
    if source.startswith(("http://", "https://")):
        print(f"Downloading image from URL...", file=sys.stderr)
        req = urllib.request.Request(source, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp:
            image_bytes = resp.read()
        # Guess mime type from URL or content-type
        content_type = resp.headers.get("Content-Type", "image/jpeg")
        return image_bytes, content_type
    else:
        with open(source, "rb") as f:
            image_bytes = f.read()
        ext = source.lower().rsplit(".", 1)[-1]
        mime_map = {
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "png": "image/png",
            "webp": "image/webp",
            "tiff": "image/tiff",
            "bmp": "image/bmp",
        }
        mime_type = mime_map.get(ext, "image/jpeg")
        return image_bytes, mime_type


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 gemini_ocr.py <image_path_or_url>", file=sys.stderr)
        sys.exit(1)

    source = sys.argv[1]
    image_bytes, mime_type = load_image(source)
    print(f"Image loaded: {len(image_bytes)} bytes, type: {mime_type}", file=sys.stderr)

    # Initialize Gemini client
    client = genai.Client(api_key=API_KEY)

    # Create the request with image and prompt
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=[
            types.Content(
                parts=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    types.Part.from_text(text=PROMPT),
                ]
            )
        ],
        config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=4096,
        ),
    )

    # Extract and print the response
    result_text = response.text
    print(result_text)


if __name__ == "__main__":
    main()
