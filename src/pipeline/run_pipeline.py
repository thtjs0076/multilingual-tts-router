from argparse import ArgumentParser
from pathlib import Path
import json

from src.data.langid_dataset import LanguageIDDataset
from src.inference.predict_tokens import (
    predict_tokens,
    aggregate_sentence_prediction,
)
from src.inference.predict_word import load_trained_model
from src.routing.tts_router import route_tts
from src.ssml.generate_ssml import generate_ssml


def run_pipeline(text):
    """
    Run one piece of text through the whole thing: predict each token's
    language, decide a sentence-level language + confidence, pick a voice,
    and build the SSML. Returns everything as a single dict.
    """
    checkpoint_path = Path("artifacts/checkpoints/char_rnn_langid.pt")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = load_trained_model(checkpoint_path)
    dataset = LanguageIDDataset(model)

    token_results = predict_tokens(model, dataset, text)
    sentence_result = aggregate_sentence_prediction(token_results)
    routing_result = route_tts(
        sentence_result["sentence_language"],
        sentence_result["sentence_confidence"],
    )

    ssml = generate_ssml(
        text=text,
        token_results=token_results,
        locale=routing_result["locale"] or "en-US",
        recommended_voice=routing_result["recommended_voice"],
    )

    output = {
        "input_text": text,
        "sentence_language": sentence_result["sentence_language"],
        "sentence_confidence": sentence_result["sentence_confidence"],
        "locale": routing_result["locale"],
        "recommended_voice": routing_result["recommended_voice"],
        "fallback_used": routing_result["fallback_used"],
        "tokens": token_results,
        "ssml": ssml,
    }

    return output


def main():
    parser = ArgumentParser()
    parser.add_argument("--text", required=True, help="Text to process end-to-end")
    args = parser.parse_args()

    output = run_pipeline(args.text)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()