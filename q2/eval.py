import torch
from train import Baseline, Disentangled, SimpleDataset
from torch.utils.data import DataLoader

def evaluate():
    dataset = SimpleDataset("q2/data")
    loader = DataLoader(dataset, batch_size=2)

    n_spk = len(set(dataset.labels))

    baseline = Baseline(n_spk)
    disentangled = Disentangled(n_spk)

    baseline.eval()
    disentangled.eval()

    correct_base = 0
    correct_dis = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            out1 = baseline(x)
            pred1 = out1.argmax(dim=1)
            correct_base += (pred1 == y).sum().item()

            spk, _ = disentangled(x)
            pred2 = spk.argmax(dim=1)
            correct_dis += (pred2 == y).sum().item()

            total += len(y)

    print("Baseline Accuracy:", correct_base/total)
    print("Disentangled Accuracy:", correct_dis/total)

if __name__ == "__main__":
    evaluate()