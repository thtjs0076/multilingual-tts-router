import re
import unicodedata


def normalize_text(text):
    """
    Normalize Unicode text and standardize whitespace.

    Why this matters:
    - Different Unicode forms can represent visually identical text.
    - Extra spaces and line breaks make tokenization messy.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def separate_punctuation(text):
    """
    Put spaces around punctuation so punctuation does not stay attached
    to words like 'hello,' or 'team!'.

    Example:
    'Hola, team!' -> 'Hola , team !'
    """
    text = re.sub(r"([.,!?;:()\"'])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize_text(text):
    """
    Full V1 preprocessing pipeline:
    1. Normalize text
    2. Separate punctuation
    3. Split by whitespace
    4. Remove punctuation-only tokens

    We remove punctuation-only tokens for now because the current language
    ID model is trained on word characters, not punctuation symbols.
    """
    text = normalize_text(text)
    text = separate_punctuation(text)

    raw_tokens = text.split()

    tokens = []
    for token in raw_tokens:
        if re.fullmatch(r"[.,!?;:()\"']+", token):
            continue
        tokens.append(token)

    return tokens