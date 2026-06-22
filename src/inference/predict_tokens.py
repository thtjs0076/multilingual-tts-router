from argparse import ArgumentParser
from pathlib import Path
import json
from collections import Counter

from src.data.langid_dataset import LanguageIDDataset
from src.inference.predict_word import load_trained_model, predict_word
from src.utils.text_preprocessing import tokenize_text



def predict_tokens(model, dataset, text):
    """
    Run every token through the model and collect its language guess plus
    the full probability spread, so we can see how sure it was per word.
    """
    tokens = tokenize_text(text)
    results = []

    for token in tokens:
        predicted_language, probabilities = predict_word(model, dataset, token)

        probability_dict = {
            language: prob.item()
            for language, prob in zip(model.languages, probabilities)
        }

        confidence = max(probability_dict.values())

        token_result = {
            "token": token,
            "predicted_language": predicted_language,
            "confidence": confidence,
            "probabilities": probability_dict,
        }
        results.append(token_result)

    return results

def aggregate_sentence_prediction(token_results):
    if not token_results:
        return{
            "sentence_language":None,
            "sentence_confidence":0.0,
        }
    
    predict_language = [item["predicted_language"]for item in token_results]
    language_count = Counter(predict_language)
    sentence_language = language_count.most_common(1)[0][0]

    confidence_values = [item["confidence"]for item in token_results]
    sentence_confidence = sum(confidence_values)/len(confidence_values)
    
    return{
        "sentence_language":sentence_language,
        "sentence_confidence":sentence_confidence,
    }

def main():
    parser = ArgumentParser()
    parser.add_argument("--text", required=True, help="Text to classify token by token")
    args = parser.parse_args()

    checkpoint_path = Path("artifacts/checkpoints/char_rnn_langid.pt")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = load_trained_model(checkpoint_path)
    dataset = LanguageIDDataset(model)

    token_result = predict_tokens(model,dataset,args.text)
    sentence_result = aggregate_sentence_prediction(token_result)


    output = {
        "input_text": args.text,
        "sentence_language":sentence_result["sentence_language"],
        "sentence_confidence":sentence_result["sentence_confidence"],
        "tokens": token_result,

    }

    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()