import torch

class TextConverter:
    def __init__(self, charset: str):
        self.charset = charset
        self.idx2char = ['[blank]'] + list(charset)
        self.char2idx = {c: i+1 for i, c in enumerate(charset)}

    @property
    def num_classes(self) -> int:
        return len(self.idx2char)

    def encode(self, texts):
        tgt, lengths = [], []
        for t in texts:
            t = ''.join(ch for ch in t if ch in self.char2idx)
            ids = [self.char2idx[ch] for ch in t]
            lengths.append(len(ids))
            tgt.extend(ids)
        if len(tgt) == 0:
            return torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)
        return torch.tensor(tgt, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)