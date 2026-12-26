# Project 07 - STUDY GUIDE: All Concepts, Algorithms & Techniques
### Generative AI: GANs, VAEs, Autoregressive, Diffusion, Multimodal

> Companions: `README.md`, `REFERENCES.md`, `diffusion_from_scratch.py`, `hf_image_generation.py`.

---

## 1. CONCEPT MAP
```
Generative AI = learn p(x) (or p(x|condition)) and sample new data
 ├── Autoregressive: p(x) = Π p(x_t | x_<t)  -> GPT, image GPT, WaveNet
 ├── GAN: generator vs discriminator (minimax) -> sharp samples
 ├── VAE: encoder q(z|x) + decoder p(x|z), ELBO -> smooth latent space
 ├── Normalizing flows: invertible transforms (exact likelihood)
 ├── Diffusion: learn to reverse gradual noising -> DDPM, DDIM, LDM (Stable Diffusion)
 ├── Conditioning: class / text / image guidance (CLIP, cross-attention, CFG, ControlNet)
 └── Multimodal + evaluation: CLIP, VLM, FID, CLIP score, human eval, safety
```

---

## 2. GENERATIVE MODEL FAMILIES
| Family | Idea | Pros | Cons | Examples |
|---|---|---|---|---|
| Autoregressive | predict next token/pixel | exact likelihood, stable | slow sequential sampling | GPT, LLaMA, PixelCNN |
| **GAN** | generator fools discriminator | sharp, fast sampling | unstable, mode collapse | StyleGAN, Pix2Pix, CycleGAN |
| **VAE** | encode to latent, decode back; maximize ELBO | principled latent space | blurry samples | VAE, β-VAE, VQ-VAE |
| Normalizing flow | invertible mapping to simple distribution | exact likelihood + sampling | architecture constraints | RealNVP, Glow |
| **Diffusion** | learn to denoise step by step | high quality + stable training | slow sampling (mitigated by DDIM/distillation) | DDPM, Stable Diffusion, DALL·E 2, Flux |
| Energy-based | learn unnormalized energy function | flexible | hard sampling/training | (brief) |

---

## 3. GAN (Generative Adversarial Network)
| Concept | Detail |
|---|---|
| Generator G(z) | noise z -> fake sample |
| Discriminator D(x) | probability that x is real |
| Minimax objective | `min_G max_D E[log D(x)] + E[log(1 − D(G(z)))]` |
| Training | alternate D step (real=1, fake=0) and G step (fool D) |
| Mode collapse | G produces few types of samples |
| Training instability | balance issues, need tricks (label smoothing, spectral norm, TTUR) |
| Conditional GAN (cGAN) | feed class label to G and D |
| DCGAN / StyleGAN | conv-based / style-controlled generators |
| Evaluation | FID, Inception Score, human eval |

---

## 4. VAE (Variational Autoencoder)
| Concept | Detail |
|---|---|
| Encoder | `q_φ(z|x)` -> mean μ and log-variance of latent Gaussian |
| Decoder | `p_θ(x|z)` -> reconstruct x |
| Latent space z | low-dimensional continuous representation |
| ELBO loss | `reconstruction loss + KL(q(z|x) ‖ p(z))` |
| Reparameterization trick | `z = μ + σ·ε`, `ε ~ N(0,I)` -> allows backprop through sampling |
| Posterior collapse | decoder ignores z (KL -> 0); fixes: β-VAE, free bits |
| VQ-VAE | discrete latent codes (used by many image/audio systems) |
| Use cases | representation learning, anomaly detection, latent space for diffusion |

---

## 5. DIFFUSION MODELS (the core of this project)
### 5.1 Forward process (noising)
- Schedule: `β_t` for t = 1..T (e.g., linear 1e-4 → 0.02, or cosine schedule)
- `α_t = 1 − β_t`, `ᾱ_t = Π α_s`
- Single step: `x_t = √(1−β_t)·x_{t−1} + √β_t·ε`
- **Closed form:** `q(x_t | x_0) = N(√ᾱ_t·x_0, (1−ᾱ_t)·I)` -> `x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε`
- At t=T: `ᾱ_T ≈ 0` -> pure Gaussian noise

### 5.2 Reverse process (denoising)
- Learn `p_θ(x_{t−1} | x_t)`; model predicts noise `ε_θ(x_t, t)`
- **Training loss (DDPM):** `L = E_{t,x_0,ε} [ ‖ε − ε_θ(x_t, t)‖² ]`
- Estimated mean: `μ_θ = (1/√α_t)·(x_t − (β_t/√(1−ᾱ_t))·ε_θ)`
- Posterior variance: `β̃_t = β_t·(1−ᾱ_{t−1})/(1−ᾱ_t)`; add noise `√β̃_t·z` for t>0
- Sampling: start `x_T ~ N(0,I)`, loop t = T..1

### 5.3 Training & architecture
| Piece | Detail |
|---|---|
| Noise predictor / UNet | takes `(x_t, t)` -> predicts `ε` (or `v = √ᾱ·ε − √(1−ᾱ)·x_0`) |
| Time embedding | sinusoidal -> MLP -> injected into blocks (our toy: concat; UNet: AdaGN/FiLM) |
| UNet | encoder (downsample) + bottleneck + decoder (upsample with skip connections), self/cross attention |
| Dataset size | tiny 2-moons demo -> millions of images for real models |
| EMA | exponential moving average of weights for better samples |
| Loss weighting | simple MSE on noise; v-prediction for large T / low noise |

### 5.4 Faster sampling & guidance
| Technique | Idea |
|---|---|
| DDIM | deterministic, non-Markovian sampler; fewer steps (20–50) |
| DPM-Solver / Euler / LMS schedulers | numerical solvers for the reverse ODE/SDE; 20–30 steps |
| Distillation (LCM, Turbo, SDXL-Turbo) | 1–4 step models |
| Classifier guidance | use gradient of a classifier to steer sampling |
| **Classifier-free guidance (CFG)** | `ε = ε_uncond + s·(ε_cond − ε_uncond)`; `s = guidance_scale` |
| Negative prompt | uncond/negative embedding pushed away by CFG |

### 5.5 Latent Diffusion (Stable Diffusion)
1. Train VAE to compress image `H×W×3` -> latent `h/f × w/f × 4` (~8× smaller)
2. Run diffusion **in latent space** with a UNet conditioned on text
3. Decode latent -> image with VAE decoder
- **Text conditioning:** CLIP/T5 text encoder -> cross-attention into UNet
- Pipeline components (diffusers): tokenizer, text_encoder, unet, vae, scheduler

### 5.6 Conditioning / control tools
| Tool | What it does |
|---|---|
| Text prompt | main condition |
| img2img | start from noised input image + strength |
| Inpainting / outpainting | mask-based region regeneration |
| ControlNet | extra spatial condition: edges (Canny), depth, pose, segmentation |
| LoRA / DreamBooth / textual inversion | personalization / style adaptation (small trainable adapters) |
| IP-Adapter | image prompt / style reference |
| SDXL / SD3 / Flux / DALL·E 3 / Imagen | model landscape |

---

## 6. MULTIMODAL
| Concept | Detail |
|---|---|
| CLIP | contrastive training on image–text pairs; shared embedding space; zero-shot classification, image-text similarity |
| Vision-language models (VLM) | LLaVA, GPT-4V/4o, Gemini, Qwen-VL: image encoder + LLM |
| Text-to-image metrics | CLIP score (prompt alignment), FID, human preference |
| Speech/audio | Whisper (speech-to-text), TTS (VITS, Bark), MusicGen |
| Video | temporal diffusion (Sora, Veo, Runway) |
| Other tasks | captioning, VQA, depth estimation, segmentation, OCR |

---

## 7. EVALUATION
| Metric | What it measures |
|---|---|
| **FID** | Fréchet distance between real and generated feature distributions (lower better) |
| Inception Score (IS) | sharpness + diversity proxy |
| CLIP score | image–text alignment |
| Precision/Recall (generative) | quality vs diversity separately |
| Human evaluation / Elo arenas | preference |
| Negative log-likelihood / bits-per-dim | density models |
| Mode collapse check | diversity of samples |

---

## 8. KEY FORMULAS
- Forward: `q(x_t|x_0) = N(√ᾱ_t x_0, (1−ᾱ_t)I)`
- Noise schedule: `α_t = 1−β_t`, `ᾱ_t = Π_{s≤t} α_s`
- DDPM loss: `E‖ε − ε_θ(√ᾱ_t x_0 + √(1−ᾱ_t)ε, t)‖²`
- Reverse mean: `μ_θ = (x_t − β_t/√(1−ᾱ_t)·ε_θ)/√α_t`
- CFG: `ε̂ = ε_uncond + s(ε_cond − ε_uncond)`
- VAE ELBO: `E_q[log p(x|z)] − KL(q(z|x)‖p(z))`
- GAN value: `min_G max_D E[log D(x)] + E[log(1−D(G(z)))]`
- FID: `‖μ_r − μ_g‖² + Tr(Σ_r + Σ_g − 2(Σ_rΣ_g)^{1/2})`

---

## 9. COMMON MISTAKES
1. Schedule direction mistakes (`ᾱ_t` must decrease to 0).
2. Forgetting to scale input data (diffusion expects roughly unit variance / [-1,1]).
3. Sampling loop off-by-one (should go `T−1 … 0`).
4. Adding noise at the last sampling step (t=0 should be deterministic).
5. Using `guidance_scale` with turbo/distilled models that don't need CFG (or wrong value).
6. Comparing models with FID computed on different sample sizes/preprocessing.
7. Confusing CLIP score (alignment) with FID (realism/diversity).
8. Training GANs too fast on D (D dominates -> vanishing G gradients).

---

## 10. SELF-TEST
1. Derive `x_t = √ᾱ_t x_0 + √(1−ᾱ_t) ε` from one-step noising.
2. Why does diffusion learn to predict noise instead of the clean image?
3. Write the DDPM loss and reverse sampling mean from memory.
4. What are the 5 components of a diffusers pipeline?
5. Explain classifier-free guidance formula and the role of `guidance_scale`.
6. How does latent diffusion make generation cheaper?
7. DDPM vs DDIM: difference and why DDIM is faster?
8. Compare GAN, VAE, diffusion on sample quality, training stability, sampling speed.
9. What is FID, and what is CLIP score?
10. What does ControlNet add over a text prompt?

## 11. MASTERY CHECKLIST
- [ ] I can implement a forward noising schedule and closed-form `q_sample`
- [ ] I can build and train a small noise predictor with time embeddings
- [ ] I can implement the reverse sampling loop and produce samples
- [ ] I can explain DDPM, DDIM, CFG, latent diffusion, UNet, CLIP conditioning
- [ ] I can run a `diffusers` pipeline and tune steps/guidance/seed/negative prompt
- [ ] I can explain GAN/VAE/autoregressive/diffusion tradeoffs
- [ ] I can explain FID, IS, CLIP score
- [ ] I completed all "Your Turn" tasks
