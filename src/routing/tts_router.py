from argparse import ArgumentParser
from pathlib import Path
import json

from src.data.langid_dataset import LanguageIDDataset
from src.inference.predict_tokens import predict_tokens
from src.inference.predict_word import load_trained_model
from src.utils.label_maps import (
    LANGUAGE_TO_LOCALE,
    LOCALE_TO_VOICE,
    DEFAULT_FALLBACK_VOICE,
)
from src.inference.predict_tokens import aggregate_sentence_prediction


CONFIDENCE_THRESHOLD = 0.60


def route_tts(sentence_language, sentence_confidence):
    """
    Turn the sentence-level language guess into an actual voice to use.

    Map language -> locale -> voice. If the model isn't confident enough,
    don't trust the guess and fall back to the multilingual voice instead.
    """
    locale = LANGUAGE_TO_LOCALE.get(sentence_language)

    if locale is None:
        return {
            "locale": None,
            "recommended_voice": DEFAULT_FALLBACK_VOICE,
            "fallback_used": True,
        }

    recommended_voice = LOCALE_TO_VOICE.get(locale, DEFAULT_FALLBACK_VOICE)
    fallback_used = sentence_confidence < CONFIDENCE_THRESHOLD

    if fallback_used:
        recommended_voice = DEFAULT_FALLBACK_VOICE

    return {
        "locale": locale,
        "recommended_voice": recommended_voice,
        "fallback_used": fallback_used,
    }


def main():
    parser = ArgumentParser()
    parser.add_argument("--text", required=True, help="Text to route for TTS")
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

    output = {
        "input_text": args.text,
        "sentence_language": sentence_result["sentence_language"],
        "sentence_confidence": sentence_result["sentence_confidence"],
        "locale": routing_result["locale"],
        "recommended_voice": routing_result["recommended_voice"],
        "fallback_used": routing_result["fallback_used"],
        "tokens": token_results,
    }

    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()