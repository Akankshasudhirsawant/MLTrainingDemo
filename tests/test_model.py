import torch
from model import SimpleClassifier

def test_model_output_shape():
    model = SimpleClassifier()
    model.eval()

    sample = torch.tensor([[5.0, 3.5, 1.4, 0.2]])

    with torch.no_grad():
        output = model(sample)

    assert output.shape == (1, 2)