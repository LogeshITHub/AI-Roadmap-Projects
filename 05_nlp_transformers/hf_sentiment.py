"""Project 05 (Part 3) - Hugging Face Sentiment + Subword Tokenizer Demo
=====================================================================
Covers: pipeline() inference, pretrained sentiment model,
subword tokenization (convert_ids_to_tokens), model outputs.

First run downloads ~260 MB (distilbert sentiment). Needs internet.
Run: python hf_sentiment.py
"""

try:
    from transformers import AutoTokenizer, pipeline
except ImportError:
    print("Install first: pip install transformers torch")
    raise SystemExit(1)


def main():
    print("=" * 62)
    print("1. PRETRAINED SENTIMENT PIPELINE")
    print("=" * 62)
    classifier = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
    )
    texts = [
        "AI agents are going to change how we work.",
        "This movie was a complete waste of time.",
        "The new model is okay, nothing special.",
        "I love building projects and learning new things!",
    ]
    results = classifier(texts)
    for text, result in zip(texts, results):
        print(f"{result['label']:<8} ({result['score']:.3f})  <-  {text}")

    print("\n" + "=" * 62)
    print("2. SUBWORD TOKENIZATION (how the model reads text)")
    print("=" * 62)
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    sentence = "AI agents use tools! Unbelievable tokenization."
    encoded = tokenizer(sentence, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
    print("sentence:", sentence)
    print("input_ids:", encoded["input_ids"][0].tolist())
    print("tokens   :", tokens)
    print("note: words are split into subword pieces (## = continuation piece),")
    print("      [CLS] / [SEP] are special tokens added by the tokenizer.")
    print("attention_mask (1=real token, 0=padding):", encoded["attention_mask"][0].tolist())

    print("\nDone. Next: Project 06 - LLM Engineering & RAG.")


if __name__ == "__main__":
    main()
