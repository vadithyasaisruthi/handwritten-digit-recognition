# Handwritten Digit Recognition

A beginner-friendly CNN prototype for classifying handwritten digits using MNIST and PyTorch.

## Run

```bash
pip install -r requirements.txt
python main.py --epochs 3
```

MNIST is downloaded automatically. The network uses two convolutional layers, ReLU, max pooling and fully connected layers. Cross-entropy loss and Adam are used for training. Evaluation uses the official held-out test split.

The script saves test accuracy in `results.txt`, sample predictions in `predictions.png`, and weights in `model.pt`.

## Experimental Results

The CNN model was trained on the MNIST dataset for three epochs and evaluated on the test dataset.

| Epoch | Training Loss |
|---|---:|
| 1 | 0.3479 |
| 2 | 0.0877 |
| 3 | 0.0595 |

### Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 98.36% |
| Classification Error | 1.64% |
| Final Training Loss | 0.0595 |
| Training Epochs | 3 |

### Results and Discussion

The model achieved a test accuracy of 98.36% after three training epochs. The training loss decreased consistently from 0.3479 to 0.0595, indicating effective learning of handwritten digit features.

### Conclusion

The experiment demonstrates the effectiveness of convolutional neural networks for handwritten digit classification on the MNIST dataset.

### Future Improvements

- Evaluate class-wise precision, recall and F1-score.
- Visualize misclassified images using a confusion matrix.
- Test the model on custom handwritten images.
- Develop an interactive digit recognition application.

## Reference

MNIST via https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html
