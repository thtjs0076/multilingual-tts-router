from torch.nn import Module, Linear
from torch.nn.functional import relu


class LanguageIDModel(Module):
    def __init__(self):
        self.num_chars = 47
        self.languages = ["English", "Spanish", "Finnish", "Dutch", "Polish"]
        super(LanguageIDModel, self).__init__()

        self.hidden_size = 256
        self.wx = Linear(self.num_chars, self.hidden_size)
        self.wh = Linear(self.hidden_size, self.hidden_size)
        self.output = Linear(self.hidden_size, len(self.languages))

    def forward(self, xs):
        h = relu(self.wx(xs[0]))
        for x in xs[1:]:
            h = relu(self.wx(x) + self.wh(h))
        return self.output(h)

