import torch
import torch.nn as nn

device = torch.device("cpu")

model = nn.Linear(10, 2).to(device)

x = torch.randn(4, 10).to(device)
y = torch.randint(0, 2, (4, 2)).float().to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

model.train()

for epoch in range(1):
    optimizer.zero_grad()
    output = model(x)
    loss = criterion(output, y)
    loss.backward()
    optimizer.step()

print("Loss:", loss.item())