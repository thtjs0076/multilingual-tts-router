from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import softmax

from src.models.char_rnn_langid import LanguageIDModel
from src.data.langid_dataset import LanguageIDDataset


def load_trained_model(checkpoint_path):
    """
    Load the trained character-level language ID model from disk.
    """
    model = LanguageIDModel()
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def encode_word(word, chars):
    """
    Convert a single word into the tensor format expected by the model.

    The model expects:
    (word_length x batch_size x num_chars)

    Since we are predicting one word at a time, batch_size = 1.
    """
    char_to_index = {char: idx for idx, char in enumerate(chars)}
    encoded_chars = []

    for char in word:
        if char not in char_to_index:
            raise ValueError(
                f"Character '{char}' is not in the training alphabet."
            )

        one_hot = np.zeros(len(chars), dtype=np.float32)
        one_hot[char_to_index[char]] = 1.0
        encoded_chars.append(one_hot)

    xs = torch.tensor(np.array(encoded_chars), dtype=torch.float32)
    xs = xs.unsqueeze(1)  # add batch dimension: (L x 1 x num_chars)
    return xs


def predict_word(model, dataset, word):
    """
    Predict the language of a single word and return probabilities.
    """
    xs = encode_word(word, dataset.chars)

    with torch.no_grad():
        logits = model(xs)
        probabilities = softmax(logits[0], dim=0)

    predicted_index = torch.argmax(probabilities).item()
    predicted_language = model.languages[predicted_index]

    return predicted_language, probabilities


def main():
    parser = ArgumentParser()
    parser.add_argument("--word", required=True, help="Word to classify")
    args = parser.parse_args()

    checkpoint_path = Path("artifacts/checkpoints/char_rnn_langid.pt")

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = load_trained_model(checkpoint_path)
    dataset = LanguageIDDataset(model)

    predicted_language, probabilities = predict_word(model, dataset, args.word)

    print(f"Input word: {args.word}")
    print(f"Predicted language: {predicted_language}")
    print("Probabilities:")

    for language, prob in zip(model.languages, probabilities):
        print(f"  {language}: {prob.item():.4f}")


if __name__ == "__main__":
    main()