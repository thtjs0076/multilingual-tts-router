from argparse import ArgumentParser
from pathlib import Path
import json
from xml.sax.saxutils import escape

from src.data.langid_dataset import LanguageIDDataset
from src.inference.predict_tokens import (
    predict_tokens,
    aggregate_sentence_prediction,
)
from src.inference.predict_word import load_trained_model
from src.routing.tts_router import route_tts
from src.utils.label_maps import LANGUAGE_TO_LOCALE


def generate_ssml(text, token_results, locale, recommended_voice):
    """
    Build Azure-compatible SSML from routing and token-level predictions.

    V1 rule:
    - wrap everything in <speak>
    - use one sentence-level voice
    - if a token language differs from the sentence locale,
      wrap that token with <lang xml:lang="...">
    """
    parts = []

    for item in token_results:
        token = escape(item["token"])
        token_language = item["predicted_language"]
        token_locale = LANGUAGE_TO_LOCALE.get(token_language)

        if token_locale is not None and token_locale != locale:
            parts.append(f'<lang xml:lang="{token_locale}">{token}</lang>')
        else:
            parts.append(token)

    body = " ".join(parts)

    ssml = (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
        f'xml:lang="{locale}">'
        f'<voice name="{recommended_voice}">{body}</voice>'
        f'</speak>'
    )

    return ssml


def main():
    parser = ArgumentParser()
    parser.add_argument("--text", required=True, help="Text to convert into SSML")
    args = parser.parse_args()

    checkpoint_path = Path("artifacts/checkpoints/char_rnn_langid.pt")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = load_trained_model(checkpoint_path)
    dataset = LanguageIDDataset(model)

    token_results = predict_tokens(model, dataset, args.text)
    sentence_result = aggregate_sentence_prediction(token_results)
    routing_result = route_tts(
        sentence_result["sentence_language"],
        sentence_result["sentence_confidence"],
    )

    ssml = generate_ssml(
        text=args.text,
        token_results=token_results,
        locale=routing_result["locale"] or "en-US",
        recommended_voice=routing_result["recommended_voice"],
    )

    output = {
        "input_text": args.text,
        "sentence_language": sentence_result["sentence_language"],
        "sentence_confidence": sentence_result["sentence_confidence"],
        "locale": routing_result["locale"],
        "recommended_voice": routing_result["recommended_voice"],
        "fallback_used": routing_result["fallback_used"],
        "tokens": token_results,
        "ssml": ssml,
    }

    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()