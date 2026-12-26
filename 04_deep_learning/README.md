# Project 04 - Neural Network from Scratch + PyTorch CNN + Char RNN

> Visual overview: **[FLOWCHART.png](FLOWCHART.png)** (whole topic in one image) | Full study material: **[STUDY_GUIDE.md](STUDY_GUIDE.md)** (all concepts, algorithms, techniques) | Concept-by-concept references & reference projects: **[REFERENCES.md](REFERENCES.md)**

**Goal:** Understand deep learning by *building* it - first a neural network with only NumPy
(so you see every gradient), then real CNN and RNN models in PyTorch.

## Concepts covered
### Part 1 - NumPy network (`nn_from_scratch.py`)
- Neuron, weights, biases, layers (input -> hidden -> output)
- Activation functions: ReLU (hidden), Sigmoid (output)
- Forward propagation
- Loss function: Binary Cross-Entropy
- **Backpropagation** (chain rule, gradients computed manually)
- Gradient checking (numerical vs analytic gradient)
- Gradient descent with mini-batches
- Train/test split, standardization, accuracy, confusion matrix, precision/recall/F1
- Epochs, batch size, learning rate

### Part 2 - PyTorch CNN (`pytorch_mnist_cnn.py`)
- Tensors, `nn.Module`, `Conv2d`, `MaxPool2d`, `Linear`, `ReLU`
- `CrossEntropyLoss`, `Adam` optimizer, `DataLoader`, batching, shuffling
- Training loop + evaluation loop + saving model weights
- Image classification on MNIST (10 classes)

### Part 3 - PyTorch RNN (`pytorch_rnn_text.py`)
- Sequence modeling, `Embedding`, `LSTM`, hidden state
- Next-character prediction, sampling text from the trained model

## Files
- `nn_from_scratch.py` - NumPy-only neural network (no deep-learning framework)
- `pytorch_mnist_cnn.py` - CNN on MNIST (needs internet the first time to download data)
- `pytorch_rnn_text.py` - character-level LSTM text generator
- `requirements.txt`

## How to run
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python nn_from_scratch.py
python pytorch_mnist_cnn.py --epochs 1      # CPU-friendly; uses GPU if available
python pytorch_rnn_text.py
```

## Your Turn
1. In `nn_from_scratch.py`, add a second hidden layer and see if accuracy improves.
2. Change the hidden activation from ReLU to tanh. Which trains faster? Why?
3. In the CNN, add a third conv layer or dropout; compare test accuracy.
4. In the RNN, train for 300 steps and sample 200 characters. Is it readable?
5. Print the number of trainable parameters in each model.

## Interview questions
- Walk through one forward + backward pass of a 2-layer network.
- Why ReLU instead of sigmoid in hidden layers? (vanishing gradient)
- What does a convolution layer learn? Why is it better than a dense layer for images?
- What is the vanishing gradient problem and how do LSTMs help?
