# Project 07 - REFERENCES: Concept-by-Concept (Generative AI / Diffusion)

> **எப்படி use பண்றது:** `STUDY_GUIDE.md`-ல இருக்கிற ஒவ்வொரு concept / algorithm / technique-க்கும் கீழே verified reference link கொடுத்திருக்கேன்.
> Concept படிங்க -> linked course/notebook/paper பாருங்க -> `diffusion_from_scratch.py` / `hf_image_generation.py`-ல code பண்ணுங்க -> Study Guide checklist tick.

---

## 1. CONCEPT-BY-CONCEPT REFERENCES

### 1.1 Generative Model Families (Study Guide section 2)

| Family | Code / GitHub | Docs / course / book |
|---|---|---|
| Autoregressive (GPT, PixelCNN) | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | [Dive into Deep Learning](https://d2l.ai), [Deep Learning Book](https://www.deeplearningbook.org) |
| **GAN** | [eriklindernoren/PyTorch-GAN](https://github.com/eriklindernoren/PyTorch-GAN), [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection) | [Dive into Deep Learning](https://d2l.ai), [GAN paper](https://arxiv.org/abs/1406.2661) |
| **VAE** | [AntixK/PyTorch-VAE](https://github.com/AntixK/PyTorch-VAE) | [Dive into Deep Learning](https://d2l.ai), [VAE paper](https://arxiv.org/abs/1312.6114) |
| Normalizing flows | [huggingface/diffusers](https://github.com/huggingface/diffusers) (see other generative pipelines) | [Lilian Weng - What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/), [Deep Learning Book](https://www.deeplearningbook.org) |
| **Diffusion** (DDPM, Stable Diffusion, DALL-E 2, Flux) | [huggingface/diffusion-models-class](https://github.com/huggingface/diffusion-models-class), [huggingface/diffusers](https://github.com/huggingface/diffusers) | [HF Diffusion Models Course](https://huggingface.co/learn/diffusion-course), [DDPM paper](https://arxiv.org/abs/2006.11239) |
| Energy-based models (brief) | - | [Deep Learning Book](https://www.deeplearningbook.org), [Lilian Weng - Diffusion Models](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) |

### 1.2 GAN (Study Guide section 3)

| Concept | Code / GitHub | Docs / paper |
|---|---|---|
| Generator `G(z)`, discriminator `D(x)`, minimax objective | [eriklindernoren/PyTorch-GAN](https://github.com/eriklindernoren/PyTorch-GAN) | [GAN paper (Goodfellow et al., 2014)](https://arxiv.org/abs/1406.2661), [Dive into Deep Learning](https://d2l.ai) |
| Alternating D/G training, mode collapse, instability tricks (label smoothing, spectral norm, TTUR) | [eriklindernoren/PyTorch-GAN](https://github.com/eriklindernoren/PyTorch-GAN), [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection) | [Dive into Deep Learning](https://d2l.ai), [Deep Learning Book](https://www.deeplearningbook.org) |
| Conditional GAN, DCGAN / StyleGAN | [eriklindernoren/PyTorch-GAN](https://github.com/eriklindernoren/PyTorch-GAN) | [Dive into Deep Learning](https://d2l.ai), [GAN paper](https://arxiv.org/abs/1406.2661) |
| Evaluation (FID, Inception Score, human eval) | - | [FID paper (Heusel et al., 2017)](https://arxiv.org/abs/1706.08500), [HF Diffusion Course](https://huggingface.co/learn/diffusion-course) |

### 1.3 VAE (Study Guide section 4)

| Concept | Code / GitHub | Docs / paper |
|---|---|---|
| Encoder `q(z\|x)` -> mean & log-variance, decoder `p(x\|z)`, latent space | [AntixK/PyTorch-VAE](https://github.com/AntixK/PyTorch-VAE) | [VAE paper (Kingma & Welling, 2013)](https://arxiv.org/abs/1312.6114), [Dive into Deep Learning](https://d2l.ai) |
| ELBO loss = reconstruction + KL, **reparameterization trick** `z = μ + σ·ε` | [AntixK/PyTorch-VAE](https://github.com/AntixK/PyTorch-VAE) | [VAE paper](https://arxiv.org/abs/1312.6114), [Lilian Weng - Diffusion Models](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) |
| Posterior collapse, beta-VAE, VQ-VAE | [AntixK/PyTorch-VAE](https://github.com/AntixK/PyTorch-VAE) | [Lilian Weng - Diffusion Models](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/), [Diffusers docs](https://huggingface.co/docs/diffusers/index) |
| Use in latent diffusion (VAE compresses image -> latent) | [CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion), [huggingface/diffusers](https://github.com/huggingface/diffusers) | [Latent Diffusion paper](https://arxiv.org/abs/2112.10752), [Diffusers docs](https://huggingface.co/docs/diffusers/index) |

### 1.4 Diffusion Models (Study Guide section 5) - core of this project

| Concept / Technique | Code / GitHub | Docs / paper / visual |
|---|---|---|
| Forward process: schedule (`beta`, `alpha`, `alpha_bar`), single-step noising, **closed form** `q(x_t\|x_0)` | `diffusion_from_scratch.py` in this folder, [dome272/Diffusion-Models-Pytorch](https://github.com/dome272/Diffusion-Models-Pytorch), [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) | [DDPM paper](https://arxiv.org/abs/2006.11239), [Lilian Weng - Diffusion Models](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/), [Diffusion Explainer (Polo Club)](https://poloclub.github.io/diffusion-explainer/) |
| Reverse process: learn `p(x_{t-1}\|x_t)`, **DDPM loss** `E‖ε − ε_θ(x_t,t)‖²`, estimated mean, posterior variance, sampling loop | `diffusion_from_scratch.py`, [dome272/Diffusion-Models-Pytorch](https://github.com/dome272/Diffusion-Models-Pytorch) | [DDPM paper](https://arxiv.org/abs/2006.11239), [HF Diffusion Models Course](https://huggingface.co/learn/diffusion-course), [Lilian Weng](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) |
| Noise predictor / UNet, **sinusoidal time embedding**, injection (concat / AdaGN / FiLM), skip connections | `diffusion_from_scratch.py`, [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch), [huggingface/diffusion-models-class](https://github.com/huggingface/diffusion-models-class) | [HF Diffusion Models Course](https://huggingface.co/learn/diffusion-course), [Score-Based SDE paper](https://arxiv.org/abs/2011.13456) |
| EMA weights, loss weighting / v-prediction | [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch), [CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion) | [DDPM paper](https://arxiv.org/abs/2006.11239), [Latent Diffusion paper](https://arxiv.org/abs/2112.10752) |
| **DDIM** (deterministic, fewer steps), DPM-Solver / Euler / LMS schedulers, distillation (LCM, Turbo) | [huggingface/diffusers](https://github.com/huggingface/diffusers) (`schedulers/`) | [DDIM paper](https://arxiv.org/abs/2010.02502), [Diffusers docs](https://huggingface.co/docs/diffusers/index), [HF Diffusion Course](https://huggingface.co/learn/diffusion-course) |
| Classifier guidance, **classifier-free guidance (CFG)**, guidance scale, negative prompt | [openai/guided-diffusion](https://github.com/openai/guided-diffusion), [huggingface/diffusers](https://github.com/huggingface/diffusers) | [CFG paper](https://arxiv.org/abs/2207.12598), [HF Diffusion Course](https://huggingface.co/learn/diffusion-course), [Diffusers docs](https://huggingface.co/docs/diffusers/index) |
| **Latent diffusion** (Stable Diffusion): VAE latent + UNet + text encoder, text conditioning via cross-attention | [CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion), [huggingface/diffusers](https://github.com/huggingface/diffusers) | [Latent Diffusion paper](https://arxiv.org/abs/2112.10752), [Diffusers docs - basic training](https://huggingface.co/docs/diffusers/tutorials/basic_training) |
| Text-to-image / conditional generation with diffusers pipelines | `hf_image_generation.py` in this folder | [Diffusers docs - Conditional generation](https://huggingface.co/docs/diffusers/using-diffusers/conditional_generation), [HF Diffusion Course](https://huggingface.co/learn/diffusion-course) |
| img2img, inpainting / outpainting | [huggingface/diffusers](https://github.com/huggingface/diffusers) | [Diffusers docs - Inpainting](https://huggingface.co/docs/diffusers/using-diffusers/inpaint), [HF Diffusion Course](https://huggingface.co/learn/diffusion-course) |
| **ControlNet** (edges, depth, pose, segmentation) | [lllyasviel/ControlNet](https://github.com/lllyasviel/ControlNet) | [Diffusers docs - ControlNet](https://huggingface.co/docs/diffusers/training/controlnet), [HF Diffusion Course](https://huggingface.co/learn/diffusion-course) |
| LoRA / DreamBooth / textual inversion / IP-Adapter personalization | [huggingface/diffusers](https://github.com/huggingface/diffusers) | [Diffusers docs](https://huggingface.co/docs/diffusers/index), [HF Diffusion Course](https://huggingface.co/learn/diffusion-course) |
| From-scratch notebooks on real images (tiny UNet, DDPM, CFG) | [fastai/diffusion-nbs](https://github.com/fastai/diffusion-nbs), [dome272/Diffusion-Models-Pytorch](https://github.com/dome272/Diffusion-Models-Pytorch) | [HF Diffusion Models Course](https://huggingface.co/learn/diffusion-course) |
| Research-level code + FID evaluation | [openai/guided-diffusion](https://github.com/openai/guided-diffusion) | [DDPM paper](https://arxiv.org/abs/2006.11239), [FID paper](https://arxiv.org/abs/1706.08500) |

### 1.5 Multimodal (Study Guide section 6)

| Concept | Code / GitHub | Docs / paper |
|---|---|---|
| **CLIP** (contrastive image-text embeddings, zero-shot classification) | [openai/CLIP](https://github.com/openai/CLIP) | [CLIP paper](https://arxiv.org/abs/2103.00020), [HF Transformers docs](https://huggingface.co/docs/transformers) |
| Vision-language models (LLaVA, GPT-4V/Gemini class) | [haotian-liu/LLaVA](https://github.com/haotian-liu/LLaVA), [NielsRogge/Transformers-Tutorials](https://github.com/NielsRogge/Transformers-Tutorials) | [HF Transformers docs](https://huggingface.co/docs/transformers), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Speech/audio (Whisper STT, TTS, music) | [openai/whisper](https://github.com/openai/whisper) | [HF Transformers docs](https://huggingface.co/docs/transformers) |
| Text-to-image metrics: CLIP score, FID, human preference | - | [CLIP paper](https://arxiv.org/abs/2103.00020), [FID paper](https://arxiv.org/abs/1706.08500) |

### 1.6 Evaluation, Key Formulas, Mistakes, Self-test (Study Guide sections 7-10)

| Topic | Reference |
|---|---|
| FID (feature-distribution distance), Inception Score, CLIP score | [FID paper](https://arxiv.org/abs/1706.08500), [CLIP paper](https://arxiv.org/abs/2103.00020), [HF Diffusion Course](https://huggingface.co/learn/diffusion-course) |
| Human evaluation / Elo arenas, precision-recall for generative models, mode collapse check | [HF Diffusion Models Course](https://huggingface.co/learn/diffusion-course), [Lilian Weng - Diffusion Models](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) |
| Formulas (forward closed form, loss, reverse mean, CFG, ELBO, GAN value, FID) | [DDPM paper](https://arxiv.org/abs/2006.11239), [Latent Diffusion paper](https://arxiv.org/abs/2112.10752), [Lilian Weng](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) |
| Common mistakes (schedule direction, data scale, sampling off-by-one, t=0 noise, guidance misuse, FID comparability) | [dome272/Diffusion-Models-Pytorch](https://github.com/dome272/Diffusion-Models-Pytorch) and [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) code comments; [DDPM paper](https://arxiv.org/abs/2006.11239); [HF Diffusion Models Course](https://huggingface.co/learn/diffusion-course) |
| Self-test (derive `q(x_t\|x_0)`, write DDPM loss/mean, CFG formula, diffusers pipeline parts, DDPM vs DDIM) | [DDPM paper](https://arxiv.org/abs/2006.11239), [HF Diffusion Course](https://huggingface.co/learn/diffusion-course), [Diffusers docs](https://huggingface.co/docs/diffusers/index) |

---

## 2. WHOLE-PROJECT GITHUB REPOS (Beginner -> Intermediate -> Advanced)

| Level | Repo | என்ன படிக்கணும் |
|---|---|---|
| Beginner | [huggingface/diffusion-models-class](https://github.com/huggingface/diffusion-models-class) | HF course notebooks: forward process, UNet, training loop, sampling, conditioning (units 1-4) |
| Beginner | [fastai/diffusion-nbs](https://github.com/fastai/diffusion-nbs) | Stable Diffusion from scratch notebooks: tiny UNet, DDPM, CFG, diffusers intro |
| Beginner | [dome272/Diffusion-Models-Pytorch](https://github.com/dome272/Diffusion-Models-Pytorch) | Clean minimal DDPM project on images (same scope as our toy project) |
| Beginner | [huggingface/diffusers](https://github.com/huggingface/diffusers) | Official diffusion library: pipelines, schedulers, `examples/` notebooks |
| Intermediate | [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) | Popular DDPM implementation: scheduler math, UNet, EMA, sampling variations |
| Intermediate | [CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion) | Latent Diffusion (Stable Diffusion base): VAE + diffusion in latent space, conditioning |
| Intermediate | [lllyasviel/ControlNet](https://github.com/lllyasviel/ControlNet) | Spatial conditioning (Canny, depth, pose) for diffusion |
| Advanced | [openai/guided-diffusion](https://github.com/openai/guided-diffusion) | Research-level code: classifier guidance, evaluation (FID) |
| Advanced | [openai/CLIP](https://github.com/openai/CLIP) | CLIP: text-image embeddings used for conditioning & evaluation |
| Advanced | [haotian-liu/LLaVA](https://github.com/haotian-liu/LLaVA) | Vision-language model (multimodal) |
| Advanced | [openai/whisper](https://github.com/openai/whisper) | Speech-to-text (audio generative AI) |
| Advanced | [eriklindernoren/PyTorch-GAN](https://github.com/eriklindernoren/PyTorch-GAN), [AntixK/PyTorch-VAE](https://github.com/AntixK/PyTorch-VAE) | Classic generative families for comparison (GAN, VAE) |

---

## 3. OTHER SOURCES

- **Hugging Face Diffusion Models Course (free):** https://huggingface.co/learn/diffusion-course
- **Diffusers docs:** [Index](https://huggingface.co/docs/diffusers/index) | [Basic training](https://huggingface.co/docs/diffusers/tutorials/basic_training) | [Conditional generation](https://huggingface.co/docs/diffusers/using-diffusers/conditional_generation) | [ControlNet](https://huggingface.co/docs/diffusers/training/controlnet) | [Inpainting](https://huggingface.co/docs/diffusers/using-diffusers/inpaint)
- **Diffusion Explainer (interactive visual):** https://poloclub.github.io/diffusion-explainer/
- **Lilian Weng - What are Diffusion Models?:** https://lilianweng.github.io/posts/2021-07-11-diffusion-models/
- **Papers:** [DDPM](https://arxiv.org/abs/2006.11239) | [Score-based SDE](https://arxiv.org/abs/2011.13456) | [DDIM](https://arxiv.org/abs/2010.02502) | [CFG](https://arxiv.org/abs/2207.12598) | [Latent Diffusion](https://arxiv.org/abs/2112.10752) | [GAN](https://arxiv.org/abs/1406.2661) | [VAE](https://arxiv.org/abs/1312.6114) | [CLIP](https://arxiv.org/abs/2103.00020) | [FID](https://arxiv.org/abs/1706.08500)
- **DeepLearning.AI short courses:** https://www.deeplearning.ai/short-courses/ (search "diffusion models")
- **Hugging Face Spaces:** search "stable diffusion" / "image generation" for live demos
- **Book:** [Deep Learning Book](https://www.deeplearningbook.org) (generative models chapter)

---

## 4. WHAT TO LOOK FOR IN REFERENCE CODE
1. Noise schedule math (`beta`, `alpha`, `alpha_bar`) and `q_sample`.
2. Time embedding + how `t` is injected into the UNet (FiLM/AdaGN, or concat like our toy MLP).
3. Training objective: MSE(predicted noise, true noise); optional v-prediction.
4. Sampling loop: reverse posterior mean/variance, DDIM vs DDPM steps.
5. Classifier-free guidance: conditional vs unconditional noise prediction (`guidance_scale`).
6. Data scaling to [-1, 1] and EMA of weights.

## 5. FIND MORE YOURSELF
- GitHub search: `ddpm pytorch from scratch`, `stable diffusion from scratch notebook`, `latent diffusion minimal`, `controlnet diffusers example`
- Hugging Face Spaces / Papers with Code: search "diffusion", "image generation"
