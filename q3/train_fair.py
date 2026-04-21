import torch
import torch.nn as nn
import torch.optim as optim

class FairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(100, 2)

    def forward(self, x):
        return self.fc(x)

def fairness_loss(pred, target, group):
    ce = nn.CrossEntropyLoss()
    base_loss = ce(pred, target)

    # fairness penalty
    group0 = pred[group==0]
    group1 = pred[group==1]

    if len(group0) > 0 and len(group1) > 0:
        diff = torch.abs(group0.mean() - group1.mean())
    else:
        diff = 0

    return base_loss + 0.1 * diff

def train():
    model = FairModel()
    opt = optim.Adam(model.parameters())

    for epoch in range(3):
        x = torch.randn(10,100)
        y = torch.randint(0,2,(10,))
        group = torch.randint(0,2,(10,))

        opt.zero_grad()
        pred = model(x)
        loss = fairness_loss(pred,y,group)
        loss.backward()
        opt.step()

        print("epoch",epoch,"loss",loss.item())

if __name__ == "__main__":
    train()