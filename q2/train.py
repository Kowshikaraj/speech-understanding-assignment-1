import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
import scipy.io.wavfile as wavfile

# -----------------------------
# Simple Dataset
# -----------------------------
class SimpleDataset(Dataset):
    def __init__(self, root="q2/data"):
        self.files = []
        self.labels = []

        speakers = os.listdir(root)
        for i, spk in enumerate(speakers):
            spk_dir = os.path.join(root, spk)
            if not os.path.isdir(spk_dir):
                continue

            for f in os.listdir(spk_dir):
                if f.endswith(".wav"):
                    self.files.append(os.path.join(spk_dir, f))
                    self.labels.append(i)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        sr, wav = wavfile.read(self.files[idx])
        wav = torch.tensor(wav).float()

        # convert stereo to mono
        if wav.ndim > 1:
            wav = wav.mean(dim=1)

        # pad / crop to 1 second (16000 samples)
        if len(wav) > 16000:
            wav = wav[:16000]
        else:
            pad = 16000 - len(wav)
            wav = torch.nn.functional.pad(wav, (0, pad))

        return wav, self.labels[idx]

# -----------------------------
# Baseline model
# -----------------------------
class Baseline(nn.Module):
    def __init__(self, n_spk):
        super().__init__()
        self.fc = nn.Linear(16000, n_spk)

    def forward(self, x):
        return self.fc(x)

# -----------------------------
# Disentangled model
# -----------------------------
class Disentangled(nn.Module):
    def __init__(self, n_spk):
        super().__init__()
        self.encoder = nn.Linear(16000, 256)
        self.spk = nn.Linear(256, n_spk)
        self.env = nn.Linear(256, 5)

    def forward(self, x):
        emb = self.encoder(x)
        return self.spk(emb), self.env(emb)

# -----------------------------
# Training
# -----------------------------
def train():
    dataset = SimpleDataset("q2/data")
    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    n_spk = len(set(dataset.labels))

    baseline = Baseline(n_spk)
    disentangled = Disentangled(n_spk)

    opt1 = optim.Adam(baseline.parameters(), lr=0.001)
    opt2 = optim.Adam(disentangled.parameters(), lr=0.001)

    ce = nn.CrossEntropyLoss()

    for epoch in range(3):
        for x, y in loader:
            # baseline
            opt1.zero_grad()
            out = baseline(x)
            loss = ce(out, y)
            loss.backward()
            opt1.step()

            # disentangled
            opt2.zero_grad()
            spk, env = disentangled(x)
            loss2 = ce(spk, y)
            loss2.backward()
            opt2.step()

        print("Epoch", epoch, "completed")

if __name__ == "__main__":
    train()