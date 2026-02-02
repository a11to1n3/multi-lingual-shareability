import argparse
from typing import List

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def score_sentences(model, tokenizer, sentences: List[str], device: torch.device) -> torch.Tensor:
    tokens = tokenizer(
        sentences,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    input_ids = tokens["input_ids"].to(device)
    attention_mask = tokens["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids).logits
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        shift_mask = attention_mask[:, 1:]

        log_probs = torch.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        token_log_probs = token_log_probs * shift_mask
        seq_log_probs = token_log_probs.sum(dim=-1)

    return seq_log_probs


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    model.eval()

    dataset = load_dataset("jumelet/multiblimp", args.config)[args.split]
    if args.max_examples is not None:
        dataset = dataset.select(range(min(args.max_examples, len(dataset))))

    correct = 0
    total = 0

    batch_size = args.batch_size
    for start in range(0, len(dataset), batch_size):
        batch = dataset[start : start + batch_size]
        grammatical = batch["sen"]
        ungrammatical = batch["wrong_sen"]

        scores_gram = score_sentences(model, tokenizer, grammatical, device)
        scores_ungram = score_sentences(model, tokenizer, ungrammatical, device)

        correct += (scores_gram > scores_ungram).sum().item()
        total += len(grammatical)

    accuracy = correct / total if total else 0.0
    print(f"Model: {args.model}")
    print(f"Config: {args.config}")
    print(f"Split: {args.split}")
    print(f"Examples: {total}")
    print(f"Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a causal LM on Multiblimp.")
    parser.add_argument("--model", default="distilgpt2")
    parser.add_argument("--config", default="eng")
    parser.add_argument("--split", default="train")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-examples", type=int, default=None)
    evaluate(parser.parse_args())
