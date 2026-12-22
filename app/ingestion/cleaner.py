
import re


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove control characters
    text = re.sub(r"[^\x20-\x7E\u00A0-\uFFFF\n\t]", "", text)

    # Normalize horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces immediately before and after line breaks
    text = re.sub(r"[ \t]+\n", "\n", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
