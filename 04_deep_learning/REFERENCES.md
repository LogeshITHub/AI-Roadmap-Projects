# Project 04 - REFERENCES: Concept-by-Concept (Deep Learning)

> **எப்படி use பண்றது:** `STUDY_GUIDE.md`-ல இருக்கிற ஒவ்வொரு concept / algorithm / technique-க்கும் கீழே verified reference link கொடுத்திருக்கேன்.
> Concept படிங்க -> linked docs/notebook-ல example பாருங்க -> `nn_from_scratch.py`, `pytorch_mnist_cnn.py`, `pytorch_rnn_text.py`-ல code பண்ணுங்க -> Study Guide checklist tick.

---

## 1. CONCEPT-BY-CONCEPT REFERENCES

### 1.1 Building Blocks (Study Guide section 2)

| Concept | Code / GitHub | Docs / course / video |
|---|---|---|
| Neuron, layer, weights & bias, forward pass, parameters vs hyperparameters, epoch/step/batch | [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero), [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning) | [Dive into Deep Learning](https://d2l.ai), [PyTorch nn docs](https://pytorch.org/docs/stable/nn.html), [Deep Learning Book](https://www.deeplearningbook.org) |
| Visual intuition for neurons/layers/loss/optimizers | [karpathy/micrograd](https://github.com/karpathy/micrograd) | [3Blue1Brown - Neural Networks](https://www.3blue1brown.com/topics/neural-networks), [TensorFlow Playground](https://playground.tensorflow.org) |
| Activations: Sigmoid, Tanh, **ReLU**, Leaky ReLU, GELU/SiLU, Softmax | [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning), [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection) | [PyTorch nn docs](https://pytorch.org/docs/stable/nn.html), [Dive into Deep Learning](https://d2l.ai), [Deep Learning Book](https://www.deeplearningbook.org) |
| Losses: MSE, MAE, BCE, Cross-Entropy, Hinge; output+loss pairing rule | [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning) | [PyTorch nn docs](https://pytorch.org/docs/stable/nn.html), [Dive into Deep Learning](https://d2l.ai) |

### 1.2 Backpropagation & Optimization (Study Guide section 3)

| Concept / Algorithm | Code / GitHub | Docs / course / video |
|---|---|---|
| Chain rule, computational graph, backpropagation, `autograd` | [karpathy/micrograd](https://github.com/karpathy/micrograd), [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) | [PyTorch Autograd docs](https://pytorch.org/docs/stable/autograd.html), [3Blue1Brown - Neural Networks](https://www.3blue1brown.com/topics/neural-networks), [Deep Learning Book](https://www.deeplearningbook.org) |
| Manual forward/backward + gradient check | `nn_from_scratch.py` in this folder, [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) | [PyTorch Autograd docs](https://pytorch.org/docs/stable/autograd.html) |
| Batch GD / SGD / mini-batch, learning rate, momentum, Nesterov | [d2l-ai/d2l-en](https://github.com/d2l-ai/d2l-en), [rasbt/deeplearning-models](https://github.com/rasbt/deeplearning-models) | [PyTorch Optim docs](https://pytorch.org/docs/stable/optim.html), [Dive into Deep Learning](https://d2l.ai) |
| AdaGrad, RMSProp, **Adam**, AdamW (decoupled weight decay) | [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning), [fastai/fastbook](https://github.com/fastai/fastbook) | [PyTorch Optim docs](https://pytorch.org/docs/stable/optim.html), [Dive into Deep Learning](https://d2l.ai) |
| LR scheduling (step, cosine, warmup), gradient clipping | [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning) | [PyTorch Optim docs](https://pytorch.org/docs/stable/optim.html), [Dive into Deep Learning](https://d2l.ai) |
| Vanishing / exploding gradients, initialization (Xavier/He, zeros = bad) | [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) | [Dive into Deep Learning](https://d2l.ai), [Deep Learning Book](https://www.deeplearningbook.org), [PyTorch nn docs](https://pytorch.org/docs/stable/nn.html) |

### 1.3 Regularization & Training Techniques (Study Guide section 4)

| Technique | Code / GitHub | Docs / course |
|---|---|---|
| L1/L2 weight decay, **dropout**, **BatchNorm**, **LayerNorm** | [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection), [rasbt/deeplearning-models](https://github.com/rasbt/deeplearning-models) | [PyTorch nn docs](https://pytorch.org/docs/stable/nn.html), [Dive into Deep Learning](https://d2l.ai) |
| Data augmentation (flips, crops, rotation, jitter, mixup/cutmix) | [pytorch/vision](https://github.com/pytorch/vision), [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) | [PyTorch CIFAR-10 tutorial](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html), [Dive into Deep Learning](https://d2l.ai) |
| Early stopping | [fastai/fastbook](https://github.com/fastai/fastbook) | [Dive into Deep Learning](https://d2l.ai) |
| **Transfer learning** (freeze, train head, unfreeze + small lr) | [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning), [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) | [PyTorch Transfer Learning tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) |
| Ensembling / EMA, label smoothing | [fastai/fastbook](https://github.com/fastai/fastbook), [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) | [Dive into Deep Learning](https://d2l.ai), [PyTorch tutorials](https://pytorch.org/tutorials/) |
| Mixed precision (fp16/bf16), gradient accumulation, distributed training (DDP/FSDP) | [huggingface/accelerate](https://github.com/huggingface/accelerate) | [PyTorch tutorials](https://pytorch.org/tutorials/), [Accelerate docs](https://huggingface.co/docs/accelerate/index) |

### 1.4 Architectures (Study Guide section 5)

| Architecture / Concept | Code / GitHub | Docs / course / paper |
|---|---|---|
| **MLP / Feed-forward** (`nn.Sequential`, `nn.Linear`) | [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning), [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) | [PyTorch nn tutorial](https://pytorch.org/tutorials/beginner/nn_tutorial.html) |
| **CNN basics:** convolution, kernel, stride, padding, output-size & param formulas, pooling, receptive field, 1x1 conv, global average pooling | [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection), [pytorch/vision](https://github.com/pytorch/vision) | [CS231n CNN notes](https://cs231n.stanford.edu), [PyTorch CIFAR-10 tutorial](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html), [Dive into Deep Learning](https://d2l.ai) |
| Classic CNNs: LeNet -> AlexNet -> VGG -> GoogLeNet -> **ResNet** -> EfficientNet/ConvNeXt | [pytorch/vision](https://github.com/pytorch/vision) (`torchvision/models`), [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) | [ResNet paper](https://arxiv.org/abs/1512.03385), [CS231n](https://cs231n.stanford.edu) |
| Vision Transformer (ViT), MobileNet / depthwise separable convs | [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) | [Transformers Tutorials](https://github.com/NielsRogge/Transformers-Tutorials), [PyTorch tutorials](https://pytorch.org/tutorials/) |
| CNN applications: detection (YOLO, Faster R-CNN), segmentation (U-Net, Mask R-CNN) | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics), [milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet) | [Ultralytics docs](https://docs.ultralytics.com), [PyTorch tutorials](https://pytorch.org/tutorials/) |
| **RNN:** recurrence, BPTT, vanishing/exploding, bidirectionality | [rasbt/deeplearning-models](https://github.com/rasbt/deeplearning-models), [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection) | [Dive into Deep Learning](https://d2l.ai), [PyTorch tutorials](https://pytorch.org/tutorials/) |
| **LSTM / GRU** (gates: input, forget, output, cell state) | [rasbt/deeplearning-models](https://github.com/rasbt/deeplearning-models) | [Understanding LSTM Networks (Colah)](https://colah.github.io/posts/2015-08-Understanding-LSTMs/), [Dive into Deep Learning](https://d2l.ai) |
| Char-level RNN / LSTM text generation | `pytorch_rnn_text.py` in this folder | [PyTorch Char RNN Generation tutorial](https://pytorch.org/tutorials/intermediate/char_rnn_generation_tutorial.html) |
| Encoder-decoder / seq2seq + attention bridge | [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection) | [Dive into Deep Learning](https://d2l.ai), then **Project 05** for attention |
| Autoencoder, **VAE**, **GAN**, Transformer, Diffusion (overview) | [AntixK/PyTorch-VAE](https://github.com/AntixK/PyTorch-VAE), [eriklindernoren/PyTorch-GAN](https://github.com/eriklindernoren/PyTorch-GAN), [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | [Dive into Deep Learning](https://d2l.ai) (GAN/VAE), **Project 05** (Transformer), **Project 07** (Diffusion) |

### 1.5 PyTorch API Checklist (Study Guide section 6)

| API area | Code / GitHub | Docs |
|---|---|---|
| Tensors, `nn.Module`, layers | [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning) | [PyTorch basics tutorial](https://pytorch.org/tutorials/beginner/basics/intro.html), [nn docs](https://pytorch.org/docs/stable/nn.html) |
| Autograd (`requires_grad`, `.backward()`, `.grad`, `no_grad`) | [karpathy/micrograd](https://github.com/karpathy/micrograd) | [Autograd docs](https://pytorch.org/docs/stable/autograd.html) |
| Optimizers, LR schedulers | [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning) | [Optim docs](https://pytorch.org/docs/stable/optim.html) |
| Dataset, DataLoader, transforms | [pytorch/vision](https://github.com/pytorch/vision) | [Data docs](https://pytorch.org/docs/stable/data.html), [PyTorch basics tutorial](https://pytorch.org/tutorials/beginner/basics/intro.html) |
| Train/eval mode, save/load `state_dict`, device, seeds | [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning) | [PyTorch tutorials](https://pytorch.org/tutorials/), [Dive into Deep Learning](https://d2l.ai) |

### 1.6 Debugging, Diagnostics & Metrics (Study Guide sections 7-8)

| Topic | Code / GitHub | Docs / tutorial |
|---|---|---|
| Debugging table: NaN loss, loss not decreasing, overfitting, dying ReLU, shape errors, vanishing gradients, overfit a tiny batch | [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning) | [Dive into Deep Learning](https://d2l.ai), [TensorFlow Playground](https://playground.tensorflow.org) |
| Classification metrics (accuracy, P/R/F1, top-k, ROC-AUC) | [rasbt/deeplearning-models](https://github.com/rasbt/deeplearning-models) | [scikit-learn Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html), [PyTorch tutorials](https://pytorch.org/tutorials/) |
| Detection (IoU, mAP) and segmentation (Dice, mIoU) metrics | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics), [milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet) | [Ultralytics docs](https://docs.ultralytics.com), [CS231n](https://cs231n.stanford.edu) |
| Generation metrics: perplexity, BLEU/ROUGE, FID, IS, CLIP score | [huggingface/evaluate](https://github.com/huggingface/evaluate) | [Evaluate docs](https://huggingface.co/docs/evaluate/index), **Project 07 references** (FID/CLIP score) |

### 1.7 Formula Cheat Sheet, Mistakes & Self-test (Study Guide sections 9-11)

| Need | Reference |
|---|---|
| Backprop/optimizer/CNN/LSTM formulas | [Dive into Deep Learning](https://d2l.ai), [Deep Learning Book](https://www.deeplearningbook.org), [PyTorch docs](https://pytorch.org/docs/stable/nn.html) |
| Common PyTorch mistakes (zero_grad, softmax+CE, eval mode, no_grad) | [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning) + [PyTorch basics tutorial](https://pytorch.org/tutorials/beginner/basics/intro.html) |
| Self-test concepts (derive BCE gradient, CNN shapes/params, BatchNorm vs LayerNorm) | [Dive into Deep Learning](https://d2l.ai) + [CS231n](https://cs231n.stanford.edu) + [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) |

---

## 2. WHOLE-PROJECT GITHUB REPOS (Beginner -> Intermediate -> Advanced)

| Level | Repo | என்ன படிக்கணும் |
|---|---|---|
| Beginner | [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning) | Zero-to-Mastery PyTorch: tensors, nn.Module, training loops, CNN on FashionMNIST |
| Beginner | [karpathy/micrograd](https://github.com/karpathy/micrograd) | Tiny autograd engine: backprop from scratch |
| Beginner | [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) | Video + notebooks: manual backprop -> MLP -> makemore -> GPT |
| Beginner | [rasbt/deeplearning-models](https://github.com/rasbt/deeplearning-models) | Many classic DL notebooks: MLP, CNN, RNN/LSTM side by side |
| Intermediate | [pytorch/tutorials](https://github.com/pytorch/tutorials) | Official tutorials: CNN, transfer learning, RNN/seq2seq, optimization |
| Intermediate | [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection) | Paper-by-paper PyTorch: clean training loops, CNN/RNN/transformer |
| Intermediate | [d2l-ai/d2l-en](https://github.com/d2l-ai/d2l-en) | Interactive deep learning book code (all chapters) |
| Advanced | [fastai/fastbook](https://github.com/fastai/fastbook) | Practical DL, training tricks, transfer learning |
| Advanced | [mrdbourke/tensorflow-deep-learning](https://github.com/mrdbourke/tensorflow-deep-learning) | TensorFlow course - compare frameworks (optional) |
| Advanced | [pytorch/vision](https://github.com/pytorch/vision) | Official models/transforms: ResNet, detection, segmentation |
| Advanced | [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) | timm: SOTA CNN/ViT image models |
| Advanced | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | YOLO object detection |
| Advanced | [milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet) | Image segmentation with U-Net |

---

## 3. OTHER SOURCES

- **Dive into Deep Learning (free interactive book):** https://d2l.ai
- **Deep Learning Book (free HTML):** https://www.deeplearningbook.org
- **CS231n - CNNs for Visual Recognition:** https://cs231n.stanford.edu
- **Understanding LSTM Networks (Colah blog):** https://colah.github.io/posts/2015-08-Understanding-LSTMs/
- **3Blue1Brown - Neural Networks:** https://www.3blue1brown.com/topics/neural-networks
- **TensorFlow Playground:** https://playground.tensorflow.org
- **Karpathy - Neural Networks: Zero to Hero:** https://karpathy.ai/zero-to-hero.html | YouTube: https://www.youtube.com/@AndrejKarpathy
- **PyTorch tutorials:** https://pytorch.org/tutorials/ | **PyTorch docs:** [nn](https://pytorch.org/docs/stable/nn.html) | [optim](https://pytorch.org/docs/stable/optim.html) | [autograd](https://pytorch.org/docs/stable/autograd.html) | [data](https://pytorch.org/docs/stable/data.html)
- **Keras/PyTorch book:** *Deep Learning with Python* (François Chollet)
- **Kaggle:** "Digit Recognizer" competition notebooks

---

## 4. WHAT TO LOOK FOR IN REFERENCE CODE
1. Manual forward + backward (no autograd) vs PyTorch autograd - compare with `nn_from_scratch.py`.
2. Gradient checking / gradient clipping.
3. `model.train()` vs `model.eval()` and `torch.no_grad()`.
4. Saving/loading `state_dict`; reproducibility with seeds.
5. CNN shape flow: `Conv2d -> ReLU -> MaxPool -> Flatten -> Linear` (print shapes!).
6. Clean training loop structure: zero_grad -> forward -> loss -> backward -> step.

## 5. FIND MORE YOURSELF
- GitHub search: `mnist cnn pytorch`, `neural network from scratch numpy`, `lstm text generation pytorch`, `pytorch transfer learning example`, `pytorch unet segmentation`
- Kaggle: "Digit Recognizer", "CIFAR-10" notebooks
