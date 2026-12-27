"""Load the saved URL CNN or log LSTM and score a CSV without opening URLs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

ROOT = Path(__file__).resolve().parent

class CharCNN(nn.Module):
    def __init__(self, n_chars):
        super().__init__()
        self.emb = nn.Embedding(n_chars, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, 5)
        self.drop = nn.Dropout(.3)
        self.out = nn.Linear(128, 1)
    def forward(self, x):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.out(self.drop(h.amax(dim=2))).squeeze(1)

class LogLSTM(nn.Module):
    def __init__(self, n_events, emb=16, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(n_events, emb, padding_idx=0)
        self.rnn = nn.LSTM(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)
    def forward(self, x, n):
        packed = pack_padded_sequence(self.emb(x), n, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)
        return self.out(h[-1]).squeeze(-1)

def encode_urls(texts, vocab, L):
    x = np.zeros((len(texts), L), dtype=np.int64)
    for i, s in enumerate(texts):
        ids = [vocab.get(c, 1) for c in s[:L]]
        x[i, :len(ids)] = ids
    return torch.from_numpy(x)

def encode_events(texts, vocab, L):
    x = np.zeros((len(texts), L), dtype=np.int64)
    n = np.ones(len(texts), dtype=np.int64)
    for i, s in enumerate(texts):
        ids = [vocab.get(e, 1) for e in s.split()][:L]
        x[i, :len(ids)] = ids
        n[i] = max(len(ids), 1)
    return torch.from_numpy(x), torch.from_numpy(n)

def score_frame(df, model_dir=ROOT / "models"):
    if ("url" in df) == ("events" in df):
        raise ValueError("Provide exactly one column named url or events")
    kind = "url" if "url" in df else "events"
    ck = torch.load(model_dir / ("url_cnn.pt" if kind == "url" else "hdfs_lstm.pt"),
                    map_location="cpu", weights_only=True)
    vocab, L = ck["vocab"], ck["L"]
    texts = df["url" if kind == "url" else "events"].fillna("").astype(str).tolist()
    if kind == "url":
        model = CharCNN(len(vocab)+2)
        x = encode_urls(texts, vocab, L)
        inputs = (x,)
    else:
        model = LogLSTM(len(vocab)+2)
        inputs = encode_events(texts, vocab, L)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    with torch.no_grad():
        parts = [torch.sigmoid(model(*(x[i:i+1024] for x in inputs))).numpy()
                 for i in range(0, len(df), 1024)]
    scores = np.concatenate(parts) if parts else np.array([], dtype=float)
    out = df.copy()
    out["score"] = scores
    out["alert"] = (scores >= ck["threshold"]).astype(int)
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    result = score_frame(pd.read_csv(args.input))
    result.to_csv(args.output, index=False)
    print(result.head().to_string(index=False))
    print(f"Saved {len(result)} rows to {args.output}")

if __name__ == "__main__":
    main()
