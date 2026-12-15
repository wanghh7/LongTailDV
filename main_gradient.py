import argparse
import hashlib
import json
from pathlib import Path
import re

import torch
from huggingface_hub import hf_hub_download
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, __version__

from utils import load_data, write_artifact


def classification_ntk(inputs, logits, labels):
    """Residual and output-layer NTK for the probability of the observed class."""
    probabilities = logits.double().softmax(dim=1)
    targets = F.one_hot(labels, num_classes=logits.size(1))
    confidence = probabilities.gather(1, labels[:, None])
    delta = confidence * (targets - probabilities)
    # Each weight gradient is the outer product of delta and the head input.
    inputs = inputs.double()
    kernel = (inputs @ inputs.T) * (delta @ delta.T)
    return 1 - confidence.flatten(), kernel


@torch.no_grad()
def encode(texts, config, args, revision, device, dtype):
    classifier = args.classifier
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    classes = len(config["labels"])
    if classifier:
        model, info = AutoModelForSequenceClassification.from_pretrained(
            args.model, revision=revision, dtype=dtype, output_loading_info=True
        )
        head = model.get_submodule(classifier)
        if not isinstance(head, torch.nn.Linear) or head.out_features != classes:
            raise ValueError("The classifier must be a linear layer with one row per class")
        if any(key.startswith(classifier + ".") for key in info["missing_keys"]):
            raise ValueError(f"Missing classifier weights in {args.model}")
        captured = []
        handle = head.register_forward_hook(
            lambda module, args, output: captured.append((args[0], output))
        )
        prompts = texts
    else:
        template = config.get("prompt", "{text}")
        if "{text}" not in template:
            raise ValueError("The prompt must include {text}")
        words = config.get("verbalizers", config["labels"])
        if not isinstance(words, list) or len(words) != classes:
            raise ValueError("Provide one verbalizer per class in label order")
        ids = tokenizer(words, add_special_tokens=False).input_ids
        if any(len(tokens) != 1 for tokens in ids) or len(set(tokens[0] for tokens in ids)) != classes:
            raise ValueError("Use distinct single-token verbalizers for this tokenizer")
        token_ids = [tokens[0] for tokens in ids]
        tokenizer.truncation_side = "left"
        prompts = [template.format(text=text) for text in texts]
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, dtype=dtype)
        head = model.get_output_embeddings()
        if not isinstance(head, torch.nn.Linear):
            raise ValueError("Expected a linear language model head")

    model.to(device).eval()
    order = sorted(range(len(texts)), key=lambda i: len(prompts[i]))
    embeddings, inputs, logits = [], [], []
    for start in range(0, len(order), args.batch_size):
        batch = [prompts[i] for i in order[start:start + args.batch_size]]
        tokens = tokenizer(
            batch, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt"
        ).to(device)
        mask = tokens.attention_mask
        lengths = mask.sum(dim=1)
        if classifier:
            output = model(**tokens, output_hidden_states=True)
            hidden = output.hidden_states[-1]
            if len(captured) != 1:
                raise ValueError("Select the final linear layer that produces the class logits")
            features, linear_output = captured.pop()
            scores = output.logits
            if features.ndim != 2 or scores.shape != (len(batch), classes):
                raise ValueError("The classifier must receive one feature vector per text")
            if not torch.equal(linear_output, scores):
                raise ValueError("The selected linear layer must produce the class logits")
        else:
            hidden = model.base_model(**tokens, use_cache=False).last_hidden_state
            rows = torch.arange(len(batch), device=device)
            features = hidden[rows, lengths - 1]
            bias = head.bias[token_ids].float() if head.bias is not None else None
            scores = F.linear(features.float(), head.weight[token_ids].float(), bias)

        pooled = (hidden.float() * mask.unsqueeze(-1)).sum(dim=1) / lengths[:, None]
        embeddings.append(pooled.cpu())
        inputs.append(features.float().cpu())
        logits.append(scores.float().cpu())
    if classifier:
        handle.remove()
    restore = torch.argsort(torch.tensor(order))
    features = torch.cat(inputs)[restore]
    if head.bias is not None:
        features = F.pad(features, (0, 1), value=1)
    return torch.cat(embeddings)[restore], features, torch.cat(logits)[restore]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Prepared dataset directory")
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local checkpoint directory")
    parser.add_argument("--revision", help="Hugging Face branch, tag or commit")
    parser.add_argument("--classifier", help="Final linear layer of a sequence classifier")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 1:
        parser.error("--batch-size and --max-length must be positive")
    return args


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def checkpoint_identity(model, revision):
    path = Path(model)
    if path.is_dir():
        if revision:
            raise ValueError("--revision applies to Hugging Face model IDs")
        files = []
        for file in sorted(path.rglob("*")):
            if file.is_file():
                metadata = file.stat()
                files.append((str(file.relative_to(path)), metadata.st_mtime_ns, metadata.st_size))
        return {"checkpoint": str(path.resolve()), "files": files}
    config = Path(hf_hub_download(model, "config.json", revision=revision))
    return {"checkpoint": model, "commit": config.parent.name}


def prepare(args):
    config, texts, n_valid, contributors = load_data(args.data)
    model = checkpoint_identity(args.model, args.revision)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    manifest = {
        "format": 1,
        "dataset": str(args.data.resolve()),
        "dataset_hash": digest([config, texts, n_valid, [
            (name, rows.start, rows.stop, labels, is_real)
            for name, (rows, labels, is_real) in contributors.items()
        ]]),
        "model": model,
        "classifier": args.classifier,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "device": device,
        "dtype": str(dtype),
        "torch": torch.__version__,
        "transformers": __version__,
    }
    dataset_name = re.sub(r"[^A-Za-z0-9_-]+", "-", args.data.resolve().name)
    if "files" in model:
        checkpoint = model["checkpoint"]
        backbone = f"{Path(checkpoint).name}-{digest(checkpoint)[:8]}"
    else:
        backbone = args.model.replace("/", "--")
    backbone_name = re.sub(r"[^A-Za-z0-9_-]+", "-", backbone)
    run = args.output_dir / dataset_name / backbone_name[:100] / digest(manifest)[:20]
    cache = run / "features.pt"
    if cache.is_file():
        features = torch.load(cache, map_location="cpu", weights_only=True)
    else:
        print(f"Encoding {len(texts)} texts with {args.model}")
        features = encode(texts, config, args, model.get("commit"), device, dtype)
        write_artifact(cache, lambda file: torch.save(features, file))

    write_artifact(run / "run.json", lambda file: file.write(json.dumps(manifest, indent=2).encode() + b"\n"))
    print(f"Run directory: {run}")
    return features, n_valid, contributors, run, device


if __name__ == "__main__":
    prepare(parse_args())
