import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


def get_data_path(filename):
    path = os.path.join(
        os.path.dirname(__file__), os.pardir, os.pardir, "data", filename
    )
    if not os.path.exists(path):
        path = os.path.join(
            os.path.dirname(__file__), filename
        )
    if not os.path.exists(path):
        raise Exception("Could not find data file: {}".format(filename))
    return path


class LanguageIDDataset(Dataset):
    def __init__(self, model):
        self.model = model

        data_path = get_data_path("lang_id.npz")

        with np.load(data_path) as data:
            self.chars = data["chars"]
            self.language_codes = data["language_codes"]
            self.language_names = data["language_names"]
            self.train_x = data["train_x"]
            self.train_y = data["train_y"]
            self.train_buckets = data["train_buckets"]
            self.dev_x = data["dev_x"]
            self.dev_y = data["dev_y"]
            self.dev_buckets = data["dev_buckets"]
            self.test_x = data["test_x"]
            self.test_y = data["test_y"]
            self.test_buckets = data["test_buckets"]

    def __len__(self):
        return len(self.train_x)

    def _encode(self, inp_x, inp_y):
        xs = []
        for i in range(inp_x.shape[1]):
            if np.all(np.array(inp_x[:, i]) == -1):
                break

            x = np.eye(len(self.chars))[np.array(inp_x[:, i], dtype=int)]
            xs.append(x)

        y = np.eye(len(self.language_names))[inp_y]

        if len(inp_x) == 1:
            return (
                torch.nn.functional.pad(
                    torch.tensor(xs, dtype=torch.float),
                    (0, 0, 0, 0, 0, 10 - len(xs)),
                ),
                torch.tensor(y, dtype=torch.float),
            )

        return torch.tensor(xs, dtype=torch.float), torch.tensor(y, dtype=torch.float)

    def _predict(self, split="test"):
        if split == "dev":
            data_x = self.dev_x
            data_y = self.dev_y
            buckets = self.dev_buckets
        else:
            data_x = self.test_x
            data_y = self.test_y
            buckets = self.test_buckets

        all_predicted = []
        all_correct = []

        for bucket_id in range(buckets.shape[0]):
            start, end = buckets[bucket_id]
            xs, _ = self._encode(data_x[start:end], data_y[start:end])
            predicted = self.model(xs)

            all_predicted.extend(list(predicted.data))
            all_correct.extend(list(data_y[start:end]))

        sftmax = nn.Softmax()
        all_predicted_probs = [sftmax(torch.tensor(i)) for i in all_predicted]
        all_predicted = [i.argmax() for i in all_predicted_probs]
        all_correct = np.asarray(all_correct)

        return all_predicted_probs, all_predicted, all_correct

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        ret = self._encode(self.train_x[idx:idx + 1], self.train_y[idx:idx + 1])
        return {"x": torch.squeeze(ret[0]), "label": torch.squeeze(ret[1])}

    def get_validation_accuracy(self):
        _, dev_predicted, dev_correct = self._predict("dev")
        dev_accuracy = np.mean(dev_predicted == dev_correct)
        return dev_accuracy
