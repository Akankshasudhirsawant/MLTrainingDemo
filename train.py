import json
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from model import SimpleClassifier

# -----------------------------
# Load configuration
# -----------------------------
config = {
    "epochs": 20,
    "learning_rate": 0.01,
    "checkpoint_path": "checkpoint.pth",
    "log_path": "training_log.txt"
}

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("data/dataset.csv")

X = torch.tensor(
    df[["feature1", "feature2", "feature3", "feature4"]].values,
    dtype=torch.float32
)

y = torch.tensor(
    df["label"].values,
    dtype=torch.long
)

# -----------------------------
# Create model
# -----------------------------
model = SimpleClassifier()

criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=config["learning_rate"]
)

# -----------------------------
# Training Loop
# -----------------------------
model.train()

final_loss = None

for epoch in range(config["epochs"]):

    optimizer.zero_grad()

    outputs = model(X)

    loss = criterion(outputs, y)

    loss.backward()

    optimizer.step()

    final_loss = loss.item()

    print(
        f"Epoch {epoch + 1}/{config['epochs']}  Loss = {final_loss:.4f}"
    )

# -----------------------------
# Save checkpoint
# -----------------------------
torch.save(model.state_dict(), config["checkpoint_path"])

# -----------------------------
# Save training log
# -----------------------------
with open(config["log_path"], "w") as f:
    f.write(f"Final Training Loss: {final_loss:.4f}")

print("\nTraining completed successfully!")
print("Checkpoint saved.")
print("Training log saved.")