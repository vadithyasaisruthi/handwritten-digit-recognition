# Handwritten Digit Recognition

A beginner-friendly CNN prototype for classifying handwritten digits using MNIST and PyTorch.

## Run

```bash
pip install -r requirements.txt
python main.py --epochs 3
```

MNIST is downloaded automatically. The network uses two convolutional layers, ReLU, max pooling and fully connected layers. Cross-entropy loss and Adam are used for training. Evaluation uses the official held-out test split.

The script saves test accuracy in `results.txt`, sample predictions in `predictions.png`, and weights in `model.pt`.

## Status

Starter implementation; full training and evaluation have not yet been run. Report measured results after execution.

## Reference

MNIST via https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html
