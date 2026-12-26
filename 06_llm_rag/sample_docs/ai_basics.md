# AI Basics: From Machine Learning to RAG

## Machine Learning Types
Supervised learning trains a model on input-output pairs. It is used for classification and regression.
Unsupervised learning finds patterns without labels, for example clustering customers or reducing dimensions.
Reinforcement learning trains an agent to take actions in an environment to maximize a reward signal.

## Neural Networks and Deep Learning
A neural network is made of layers of neurons. Each layer applies weights, a bias and an activation function.
Deep learning uses many layers. Convolutional neural networks are good at images.
Recurrent networks and transformers are good at sequences. Backpropagation computes gradients and gradient descent updates the weights.

## Transformers and Large Language Models
A transformer is a neural network architecture built on self-attention. Attention lets each token weigh the relevance of every other token.
A large language model is a transformer trained to predict the next token on huge amounts of text.
LLMs are autoregressive: they generate text one token at a time. Tokenization splits text into subword tokens.

## Prompting and Fine-Tuning
Prompt engineering designs the instructions and context given to an LLM. Few-shot prompting includes examples in the prompt.
Chain-of-thought prompting asks the model to reason step by step.
Fine-tuning updates model weights on task-specific data. Parameter-efficient fine-tuning methods like LoRA train small adapter matrices instead of the whole model.
Retrieval-Augmented Generation (RAG) does not change the model weights. Instead, RAG retrieves relevant documents at query time and puts them into the prompt.

## RAG and Hallucinations
Hallucination is when a language model produces plausible but incorrect or unsupported information.
RAG reduces hallucinations by grounding answers in retrieved source documents and asking the model to answer only from the provided context.
A RAG pipeline has two phases. Indexing loads documents, chunks them into smaller pieces, converts each chunk into an embedding and stores the vectors in a vector database.
Retrieval embeds the user question, finds the top-k most similar chunks using cosine similarity and adds them to the prompt as context.

## Embeddings and Vector Search
An embedding is a dense vector that represents the meaning of text. Texts with similar meaning have embeddings that are close together.
Cosine similarity measures the angle between two vectors and is a common way to compare embeddings.
A vector store stores embeddings and supports fast nearest-neighbour search.

## Evaluation
Model evaluation uses metrics such as accuracy, precision, recall and F1. For RAG systems we evaluate retrieval quality and answer faithfulness.
Always keep a test set that was not used during training and check for overfitting.
