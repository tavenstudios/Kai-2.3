import json

class CharTokenizer:
    def __init__(self, vocab=None):
        self.vocab = list(vocab) if vocab is not None else []
        self.stoi = {c:i for i,c in enumerate(self.vocab)}
        self.itos = {i:c for c,i in self.stoi.items()}
    @property
    def vocab_size(self): return len(self.vocab)
    @classmethod
    def from_text(cls, text):
        vocab = sorted(set(text))
        return cls(vocab)
    def encode(self, s):
        unk = self.stoi.get(' ', 0)
        return [self.stoi.get(c, unk) for c in s]
    def decode(self, ids):
        return ''.join(self.itos.get(int(i), ' ') for i in ids)
    def save(self, path):
        with open(path,'w') as f: json.dump({"vocab": self.vocab}, f)
    @classmethod
    def load(cls, path):
        with open(path) as f: data=json.load(f)
        return cls(data["vocab"])
