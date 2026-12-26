# Papers & Resources - Advanced AI Reading List

Read in this order after finishing Projects 01-10. One paper per week, write a 10-line summary.

## 1. Foundations (deep learning)
- **Adam: A Method for Stochastic Optimization** (Kingma & Ba, 2014) - the default optimizer.
- **Deep Residual Learning (ResNet)** (He et al., 2015) - residual connections enable very deep nets.
- **Dropout** (Srivastava et al., 2014) - regularization for neural networks.
- **Batch Normalization** (Ioffe & Szegedy, 2015) - stabilizing deep network training.

## 2. Transformers & LLMs
- **Attention Is All You Need** (Vaswani et al., 2017) - the Transformer architecture. Must read.
- **BERT** (Devlin et al., 2018) - masked language modeling, encoder-only.
- **Language Models are Few-Shot Learners (GPT-3)** (Brown et al., 2020) - in-context learning.
- **Scaling Laws for Neural Language Models** (Kaplan et al., 2020) - loss vs params/data/compute.
- **Training Compute-Optimal Large Language Models (Chinchilla)** (Hoffmann et al., 2022) - data and params should scale together.
- **LLaMA** (Touvron et al., 2023) - open foundation models, efficient architecture choices.

## 3. Fine-tuning, RLHF, alignment
- **LoRA: Low-Rank Adaptation of Large Language Models** (Hu et al., 2021) - cheap parameter-efficient fine-tuning.
- **Training Language Models to Follow Instructions with Human Feedback (InstructGPT)** (Ouyang et al., 2022) - the RLHF recipe (SFT -> RM -> PPO).
- **Direct Preference Optimization (DPO)** (Rafailov et al., 2023) - alignment without RL.
- **Constitutional AI** (Bai et al., 2022) - AI feedback for harmlessness.

## 4. Reasoning, agents, tools
- **Chain-of-Thought Prompting** (Wei et al., 2022) - step-by-step reasoning improves accuracy.
- **ReAct: Synergizing Reasoning and Acting in Language Models** (Yao et al., 2022) - the thought/action/observation loop.
- **Toolformer** (Schick et al., 2023) - LMs learn to call APIs.
- **Reflexion** (Shinn et al., 2023) - agents improve from verbal self-feedback.
- **Model Context Protocol (MCP)** spec - https://modelcontextprotocol.io

## 5. Retrieval & knowledge
- **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** (Lewis et al., 2020) - the original RAG paper.
- **Sentence-BERT** (Reimers & Gurevych, 2019) - practical sentence embeddings.
- **Dense Passage Retrieval** (Karpukhin et al., 2020) - embedding-based retrieval.

## 6. Generative models
- **Denoising Diffusion Probabilistic Models (DDPM)** (Ho et al., 2020) - diffusion models.
- **High-Resolution Image Synthesis with Latent Diffusion Models** (Rombach et al., 2022) - Stable Diffusion.
- **Denoising Diffusion Implicit Models (DDIM)** (Song et al., 2020) - faster sampling.
- **CLIP** (Radford et al., 2021) - connecting text and images.

## 7. Reinforcement learning
- **Playing Atari with Deep Reinforcement Learning (DQN)** (Mnih et al., 2013) - deep Q-networks.
- **Proximal Policy Optimization (PPO)** (Schulman et al., 2017) - the RL algorithm behind RLHF.
- **Sutton & Barto, Reinforcement Learning: An Introduction** (free book) - the RL textbook.

## 8. Multimodal & embodied AI
- **ViT: An Image is Worth 16x16 Words** (Dosovitskiy et al., 2020) - vision transformer.
- **Flamingo / GPT-4V / LLaVA** - multimodal LLMs (survey: "A Survey on Multimodal Large Language Models", 2023).
- **RT-2: Vision-Language-Action Models** (2023) - robots controlled by VLMs.

## Free courses & channels
- Andrej Karpathy - "Neural Networks: Zero to Hero" (YouTube) + "Let's build GPT"
- 3Blue1Brown - neural networks + linear algebra series
- fast.ai - Practical Deep Learning for Coders
- Andrew Ng - Machine Learning / Deep Learning Specializations
- Hugging Face NLP Course (free) - https://huggingface.co/learn
- DeepLearning.AI short courses (RAG, agents, fine-tuning)
- StatQuest (YouTube) - ML algorithms explained simply
- Papers with Code - https://paperswithcode.com

## Specialization tracks (pick one after the roadmap)
1. **LLM / Foundation Model Engineer** - pretraining, fine-tuning, evals, inference optimization (vLLM, quantization)
2. **Agent / AI Engineer** - tool use, MCP, LangGraph, evals, guardrails, production agents
3. **MLOps / Platform Engineer** - serving, monitoring, CI/CD for ML, cost, Kubernetes
4. **Research Scientist** - math, RL, alignment, scaling laws, publish papers
5. **Computer Vision / Robotics** - detection, segmentation, VLA models, embodied AI
