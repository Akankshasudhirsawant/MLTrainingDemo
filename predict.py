import torch
from model import SimpleClassifier

# Create the model
model = SimpleClassifier()

# Load saved weights
model.load_state_dict(torch.load("checkpoint.pth", map_location=torch.device("cpu")))
# Switch to evaluation mode
model.eval()

# New sample data
sample = torch.tensor([[5.0, 3.5, 1.4, 0.2]], dtype=torch.float32)

# Make prediction
with torch.no_grad():
    output = model(sample)
    prediction = torch.argmax(output, dim=1)

print("Predicted Class:", prediction.item())