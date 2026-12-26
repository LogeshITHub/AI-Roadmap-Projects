# Project 04 - STUDY GUIDE: All Concepts, Algorithms & Techniques
### Deep Learning: Neural Networks, CNNs, RNNs, Training Techniques

> Companions: `README.md`, `REFERENCES.md`, `nn_from_scratch.py`, `pytorch_mnist_cnn.py`, `pytorch_rnn_text.py`.

---

## 1. CONCEPT MAP
```
Deep Learning
 ├── Building blocks: neuron, weights, bias, layers, activations, loss
 ├── Learning: forward pass, backpropagation, gradient descent, optimizers
 ├── Regularization: L1/L2, dropout, batch/layer norm, augmentation, early stopping
 ├── Architectures: MLP, CNN, RNN/LSTM/GRU, Autoencoder, GAN, Transformer (P05), Diffusion (P07)
 ├── Training engineering: DataLoader, init, LR schedules, mixed precision, checkpointing
 └── Evaluation & debugging: metrics, loss curves, gradient checks, overfit-tiny-batch
```

---

## 2. BUILDING BLOCKS
| Concept | Meaning / formula |
|---|---|
| Neuron (perceptron) | `z = Σ wᵢxᵢ + b`, then activation `a = f(z)` |
| Layer | many neurons in parallel: `Z = XW + b` |
| Weights & bias | learnable parameters; bias shifts the activation |
| Forward pass | input → layers → prediction (cached intermediates for backprop) |
| Loss function | scalar measuring error; training minimizes it |
| Parameter / hyperparameter | learned (W, b) vs chosen (lr, layers, batch size) |
| Epoch / step / batch | full pass over data / one optimizer update / subset of samples |
| Epoch vs iteration | 1 epoch = N/batch_size steps |

### Activation functions
| Activation | Formula | Use / note |
|---|---|---|
| Sigmoid | `1/(1+e⁻ᶻ)` | binary output; saturates -> vanishing gradient |
| Tanh | `(eᶻ−e⁻ᶻ)/(eᶻ+e⁻ᶻ)` | zero-centered, still saturates |
| **ReLU** | `max(0, z)` | default hidden layer; fast; dying ReLU issue |
| Leaky ReLU | `z if z>0 else 0.01z` | fixes dying ReLU |
| GELU / SiLU | smooth ReLU variants | transformers / modern nets |
| Softmax | `e^{zᵢ}/Σⱼe^{zⱼ}` | multi-class output probabilities |

### Loss functions
| Loss | Task | Formula / note |
|---|---|---|
| MSE | regression | `(1/n)Σ(y−ŷ)²` |
| MAE | regression | `(1/n)Σ\|y−ŷ\|` (robust) |
| BCE | binary classification | `−[y log p + (1−y) log(1−p)]` |
| Cross-Entropy | multi-class (logits) | `−log p[correct class]`; use `CrossEntropyLoss` on raw logits |
| Hinge | SVM-style | `max(0, 1 − y·f(x))` |

**Key rule:** output activation + loss pairing — binary sigmoid + BCE; multi-class softmax + CE (PyTorch `CrossEntropyLoss` expects logits, not softmax).

---

## 3. BACKPROPAGATION & OPTIMIZATION
| Concept | Detail |
|---|---|
| Chain rule | `∂L/∂W = ∂L/∂a · ∂a/∂z · ∂z/∂W`; backprop = dynamic programming over the computation graph |
| Computational graph | nodes = operations, edges = tensors; backward pass applies chain rule from loss to inputs |
| `autograd` | PyTorch records operations and calls `.backward()` automatically |
| Gradient check | compare analytic gradient vs numeric `(L(w+h)−L(w−h))/2h` |
| Gradient descent | `θ ← θ − η∇L` |
| Batch GD / SGD / mini-batch | full / single / batch of 32–256 typical |
| Momentum | `v ← βv + ∇L; θ ← θ − ηv` (β≈0.9) |
| Nesterov momentum | momentum evaluated at lookahead position |
| AdaGrad | per-parameter lr scaled by historical squared grads |
| RMSProp | exponential moving average of squared grads |
| **Adam** | momentum + RMSProp (bias-corrected); default `lr=1e-3` |
| AdamW | Adam + decoupled weight decay (transformers default) |
| LR scheduling | step decay, cosine annealing, warmup + decay |
| Gradient clipping | `clip_grad_norm_` prevents exploding gradients (RNNs) |
| Vanishing / exploding gradients | deep nets/RNNs; fixes: ReLU, residual, BatchNorm, LSTM/GRU, gradient clipping |
| Initialization | zeros = bad (symmetry); Xavier/Glorot (tanh/sigmoid); He/Kaiming (ReLU) |

---

## 4. REGULARIZATION & TRAINING TECHNIQUES
| Technique | How it works |
|---|---|
| L2 weight decay | penalty `λ‖W‖²` |
| L1 | penalty `λ‖W‖₁` -> sparsity |
| **Dropout** | randomly zero units during training (p=0.2–0.5); off at eval |
| BatchNorm | normalize activations per mini-batch (mean 0, var 1) + learnable scale/shift |
| LayerNorm | per-sample normalization (transformers) |
| Data augmentation | flips, crops, rotations, color jitter, mixup/cutmix |
| Early stopping | stop when validation loss stops improving |
| Transfer learning | pretrained backbone; freeze layers, train head; then unfreeze & fine-tune with small lr |
| Ensembling / EMA | average multiple models / weights |
| Label smoothing | soft targets to reduce overconfidence |
| Mixed precision (fp16/bf16) | faster, less memory |
| Gradient accumulation | simulate bigger batch on small GPU |
| Distributed training | data parallel (DDP), model parallel, FSDP (concept) |

---

## 5. ARCHITECTURES

### 5.1 MLP / Feed-forward
Input -> hidden layers (Linear + ReLU) -> output. Good for tabular, small tasks. `nn.Sequential`, `nn.Linear`.

### 5.2 CNN (Convolutional Neural Network)
| Concept | Detail |
|---|---|
| Convolution | `(kernel * image)` sliding filter -> feature map; learns edges → textures → objects |
| Kernel/filter size | 3×3, 5×5 common; number of filters = output channels |
| Stride (s) | step size; larger stride -> smaller output |
| Padding (p) | `"same"` keeps size; `"valid"` no pad |
| Output size | `H_out = floor((H + 2p − k)/s) + 1` |
| Parameters per conv layer | `(k·k·C_in + 1) · C_out` |
| Pooling | MaxPool (most common) / AvgPool; reduces size, adds translation invariance |
| Receptive field | region of input that affects one output |
| 1×1 convolution | channel mixing, cheap dimension change (bottleneck) |
| BatchNorm | stabilizes + speeds training |
| Residual connection | `y = x + F(x)` (ResNet) -> trains very deep nets, solves vanishing gradient |
| Global average pooling | replaces big FC layers (fewer params) |
| Classic CNNs | LeNet → AlexNet → VGG → GoogLeNet (Inception) → ResNet → EfficientNet / ConvNeXt |
| Modern alternatives | Vision Transformer (ViT), MobileNet depthwise separable convs |
| Applications | classification, object detection (YOLO, Faster R-CNN), segmentation (U-Net, Mask R-CNN), OCR |

### 5.3 RNN / sequence models
| Concept | Detail |
|---|---|
| Recurrence | `h_t = f(W_h h_{t−1} + W_x x_t + b)`; shares weights over time |
| BPTT | backprop through time (unroll the loop) |
| Vanishing/exploding | long sequences -> gradients decay/explode; clip gradients |
| **LSTM** | gates: input `i`, forget `f`, output `o`, cell state `c`; keeps long-term memory |
| GRU | reset + update gates; simpler, fewer params than LSTM |
| Bidirectional RNN | reads past + future (not for causal generation) |
| Encoder–decoder / seq2seq | encoder compresses input, decoder generates output |
| Attention | fixes bottleneck of seq2seq (bridge to Project 05) |
| Applications | time series, speech, text (legacy), hand gesture prediction |

### 5.4 Other families (know the idea)
| Model | Idea | Note |
|---|---|---|
| Autoencoder | encoder -> bottleneck -> decoder, reconstruct input | representation learning, denoising, anomaly detection |
| VAE | probabilistic latent + KL + reparameterization | generative (Project 07) |
| GAN | generator vs discriminator minimax game | sharp images, unstable training; mode collapse |
| Transformer | self-attention (Project 05) | modern default for text/vision/audio |
| Diffusion | denoise step by step (Project 07) | image/video generation |

---

## 6. PYTORCH - CONCEPT CHECKLIST
| Concept | Key API |
|---|---|
| Tensors | `torch.tensor`, `zeros`, `randn`; `.shape`, `.dtype`, `.device`, `.view/.reshape` |
| Autograd | `requires_grad=True`, `.backward()`, `.grad`, `torch.no_grad()` |
| Model | `class Net(nn.Module)` with `__init__` + `forward` |
| Layers | `nn.Linear`, `nn.Conv2d`, `nn.MaxPool2d`, `nn.ReLU`, `nn.Dropout`, `nn.BatchNorm2d`, `nn.LayerNorm`, `nn.Embedding`, `nn.LSTM` |
| Loss | `nn.CrossEntropyLoss`, `nn.BCEWithLogitsLoss`, `nn.MSELoss` |
| Optimizer | `torch.optim.SGD/Adam/AdamW` |
| Training loop | zero_grad → forward → loss → backward → step |
| Data | `Dataset`, `DataLoader(batch_size, shuffle=True)`, `transforms` |
| Modes | `model.train()`, `model.eval()` |
| Save/load | `torch.save(model.state_dict())`, `load_state_dict` |
| Device | `.to(device)`, `device = "cuda" if torch.cuda.is_available() else "cpu"` |
| Reproducibility | `torch.manual_seed(42)` |

---

## 7. DEBUGGING & DIAGNOSTICS
| Symptom | Likely cause / fix |
|---|---|
| Loss = NaN | lr too high, log(0), unstable gradients -> lower lr, clip, check data |
| Loss not decreasing | lr too low/high, wrong loss, labels misaligned, missing activation |
| Train acc high, val low | overfitting -> regularization, more data, augmentation |
| Both low | underfitting -> bigger model, train longer, better features |
| Dying ReLU | use LeakyReLU/GELU, better init, lower lr |
| Shape error | print shapes after every layer |
| Vanishing gradients | use ReLU/ResNet/BatchNorm, gradient check |
| Overfit a tiny batch | if model can't overfit 10 samples, there is a bug |

---

## 8. EVALUATION METRICS (Deep Learning)
- Classification: accuracy, precision/recall/F1, confusion matrix, top-k accuracy, ROC-AUC.
- Detection: IoU, mAP. Segmentation: pixel accuracy, Dice, mIoU.
- Regression: MSE, MAE, R².
- Generation (text): perplexity `exp(cross-entropy)`, BLEU/ROUGE; images: FID, IS, CLIP score.

---

## 9. FORMULAS CHEAT SHEET
- Neuron: `a = σ(w·x + b)`
- Cross-entropy (multi-class): `L = −log(softmax(z)[y])`
- BCE: `L = −[y log p + (1−y) log(1−p)]`
- Conv output: `(H + 2p − k)/s + 1`
- Conv params: `(k·k·C_in + 1)·C_out`
- LSTM: `f=σ(W_f·[h,x]+b_f)`, `i=σ(...)`, `o=σ(...)`, `c̃=tanh(...)`, `c=f⊙c_{t−1}+i⊙c̃`, `h=o⊙tanh(c)`
- Momentum: `v_t = βv_{t−1} + ∇L`; `θ = θ − ηv_t`
- Adam: `m_t = β₁m_{t−1}+(1−β₁)g_t`; `v_t = β₂v_{t−1}+(1−β₂)g_t²`; bias-corrected; `θ ← θ − η·m̂/(√v̂+ε)`

---

## 10. COMMON MISTAKES
1. Forgetting `optimizer.zero_grad()` -> gradients accumulate.
2. Applying softmax before `CrossEntropyLoss`.
3. Leaving model in train mode at evaluation (dropout/BN active).
4. Forgetting `shuffle=True` in train DataLoader.
5. Data normalization missing / different train vs test transforms.
6. Not using `torch.no_grad()` for evaluation (wastes memory).
7. Learning rate totally wrong (start with LR finder / small test).
8. Using accuracy for imbalanced classification.
9. Train/val loss computed differently (e.g., dropout on for val).
10. Saving only weights but not architecture/hyperparams.

---

## 11. SELF-TEST
1. Derive the gradient of BCE loss w.r.t. the output logit for sigmoid + BCE.
2. Why does ReLU help with vanishing gradients? Why can it "die"?
3. Compute the output shape of a 28×28 input through Conv(3×3, 16, pad=1) → pool(2) → Conv(3×3, 32, pad=1) → pool(2).
4. How many parameters in Conv2d(1, 16, kernel_size=3)? In Linear(32*7*7, 64)?
5. Explain LSTM gates and how they solve vanishing gradients.
6. What is the difference between BatchNorm and LayerNorm? Where is each used?
7. What happens when lr is too high? Too low?
8. How do you detect overfitting during training, and 5 ways to reduce it?
9. Why are residual connections important?
10. What is the purpose of the reparameterization trick (VAE) / GAN minimax (brief)?

## 12. MASTERY CHECKLIST
- [ ] I can implement a 2-layer NN from scratch (forward, backprop, update) and gradient-check it
- [ ] I can explain activations, losses, optimizers, and init choices with reasons
- [ ] I can build, train, evaluate and save a PyTorch CNN with a clean loop
- [ ] I can explain conv/pool/stride/padding and compute shapes/params by hand
- [ ] I can explain RNN/LSTM/GRU and train a sequence model
- [ ] I can name 8+ regularization techniques and when to use them
- [ ] I can diagnose NaN loss / non-decreasing loss / overfitting
- [ ] I completed all "Your Turn" tasks in the 3 scripts
