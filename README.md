# PyTorch_Fashion_MNIST_study
# Fashion MNIST: Batch Normalization, Optimizers and CNN

A PyTorch assignment that improves a Fashion MNIST image classifier. It adds batch normalization, explains how batch norm behaves at inference, compares three optimizers, and compares the best MLP results with the Week 12 CNN.

## About the assignment

Fashion MNIST has 70,000 grayscale clothing images (28×28 pixels) in 10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag and Ankle boot. The 60,000 training images are split into 55,000 for training and 5,000 for validation. The 10,000 test images are kept separate.

| Task | Goal |
|---|---|
| 1. Batch normalization | Add `BatchNorm1d` to the Week 11 `ImageClassifier` and compare training curves with and without it |
| 2. Inference with batch norm | Explain training versus eval behavior, the running statistics, and `model.train()` / `model.eval()` |
| 3. Optimizers | Train the batch-normalized model with SGD, Adam and RMSprop for 20 epochs at learning rate 0.01 and compare them |
| 4. CNN | Train the Week 12 CNN with 10 output classes and compare it with the earlier results |

## Requirements

- Python 3.10 or newer
- PyTorch 2.6 or newer
- torchvision, torchmetrics, matplotlib
- Jupyter (VS Code with the Jupyter extension, or Google Colab)
- A GPU is optional. The MLP runs are fast on CPU, and the CNN is slower.

Install the dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

1. Open `fashion_mnist_assignment.ipynb` and select the `.venv` kernel.
2. Run the cells from top to bottom. Fashion MNIST downloads into a local `datasets/` folder the first time.
3. Task 3 and Task 4 use the histories created by earlier cells, so do not skip cells.

## Method

- **Data:** pixels scaled to [0, 1], batch size 32, seed 42.
- **MLP:** 784 → 300 → 100 → 10. With batch norm, `BatchNorm1d` goes after each hidden `Linear` and before `ReLU`. The 10 output logits are not normalized.
- **Task 1:** SGD with learning rate 0.1 for 20 epochs, with and without batch norm.
- **Task 3:** a new batch-normalized model for each optimizer, learning rate 0.01, 20 epochs.
- **Task 4:** the Week 12 CNN (five convolution layers, three max-pool layers, two dropout layers) trained with `AdamW` at its default learning rate, for 20 epochs.
- **Metrics:** training loss, training accuracy and validation accuracy are recorded every epoch.

## Results

### Task 1: Batch normalization

Batch norm lowered the training loss at every epoch and raised training accuracy, which means faster convergence. Validation accuracy was similar for both models, about 0.87–0.89, so batch norm did not clearly improve generalization. Final validation accuracy: [no BN] without batch norm and [BN] with it.

### Task 3: Optimizers (learning rate 0.01, 20 epochs)

| Optimizer | Best validation accuracy | Best epoch | Final train accuracy | Final validation accuracy |
|---|---|---|---|---|
| SGD | 0.8918 | 16 | 0.9442 | 0.8898 |
| Adam | 0.8930 | 13 | 0.9318 | 0.8840 |
| RMSprop | 0.8908 | 13 | 0.9325 | 0.8878 |

- Adam had the highest peak validation accuracy, but all three were within 0.0022.
- Adam and RMSprop had lower loss in the first epoch. SGD had the lowest loss from about epoch 4.
- All three showed mild overfitting. SGD had the widest gap between training and validation accuracy (0.054).

### Task 4: Week 12 CNN

| Model | Best validation accuracy | Final train accuracy | Final gap |
|---|---|---|---|
| Best MLP (Adam, batch norm) | 0.8930 | 0.9318 | 0.0478 |
| Week 12 CNN (AdamW) | 0.9152 | 0.9443 | 0.0291 |

The CNN reached 0.9152 validation accuracy and [test accuracy] test accuracy. It beat every MLP and generalized better, because convolutions use local pixel patterns that the flattened MLP loses.

## Notes

- Results come from single runs with seed 42, so differences of a few thousandths between the MLPs are within normal noise.
- The CNN used a different optimizer and learning rate from the MLPs, so that comparison covers the whole setup, not only the architecture.

## Course

Built from the Week 11 (neural networks with PyTorch) and Week 12 (CNNs) notebooks.
