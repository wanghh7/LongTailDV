import csv
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import unicodedata

import torch


def text_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def write_artifact(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            write(file)
            file.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_data(root):
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    classes = config["labels"]
    if not isinstance(classes, list) or not all(isinstance(x, str) and x.strip() for x in classes):
        raise ValueError("labels must be a list of class names")
    if len(set(classes)) != len(classes) or len(classes) < 2:
        raise ValueError("Provide at least two distinct class names")
    label_ids = {label: i for i, label in enumerate(classes)}
    seen_text, seen_id = {}, {}

    def read_rows(path):
        with path.open(encoding="utf-8-sig", newline="") as file:
            for line, row in enumerate(csv.DictReader(file), 2):
                location = f"{path}:{line}"
                text = (row.get("text") or "").strip()
                key = text_key(text)
                if not key:
                    raise ValueError(f"{location}: missing text")
                if key in seen_text:
                    raise ValueError(f"{location}: same text as {seen_text[key]}")
                seen_text[key] = location
                sample_id = (row.get("id") or "").strip()
                if sample_id:
                    if sample_id in seen_id:
                        raise ValueError(f"{location}: same id as {seen_id[sample_id]}")
                    seen_id[sample_id] = location
                yield text, row, location

    texts = [text for text, _, _ in read_rows(root / "validation.csv")]
    n_valid = len(texts)
    if n_valid < 2:
        raise ValueError("Provide at least two validation texts")
    contributors = {}
    for path in sorted((root / "contributors").glob("*.csv")):
        start = len(texts)
        labels, is_real = [], []
        for text, row, location in read_rows(path):
            if row.get("label") not in label_ids:
                raise ValueError(f"{location}: unknown label {row.get('label')!r}")
            if row.get("source") not in ("real", "synthetic"):
                raise ValueError(f"{location}: expected source real or synthetic")
            texts.append(text)
            labels.append(label_ids[row["label"]])
            is_real.append(row["source"] == "real")
        if not labels:
            raise ValueError(f"{path}: empty contributor")
        contributors[path.stem] = (slice(start, len(texts)), labels, is_real)
    if not contributors:
        raise ValueError(f"No contributor CSV files under {root / 'contributors'}")
    return config, texts, n_valid, contributors


def kernel_mean(x, y, sigma):
    """Average three Gaussian kernels over all pairs, including the diagonal."""
    total = x.new_zeros((), dtype=torch.float64)
    for block in x.split(1024):
        distances = torch.cdist(block, y).square()
        for width in (sigma / 2, sigma, 2 * sigma):
            total += torch.exp(-distances / (2 * width**2)).sum(dtype=torch.float64)
    return total / (3 * len(x) * len(y))


class MKMMD:
    """Distance to a fixed validation set using three equally weighted RBF kernels."""

    def __init__(self, validation):
        self.validation = validation.double()
        distances = torch.pdist(self.validation)
        self.sigma = distances[distances > 0].median().item()
        if not math.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("Validation embeddings must contain at least two distinct vectors")
        self.mean = kernel_mean(self.validation, self.validation, self.sigma)

    def __call__(self, source):
        source = source.to(self.validation)
        within = kernel_mean(source, source, self.sigma)
        cross = kernel_mean(source, self.validation, self.sigma)
        return (within + self.mean - 2 * cross).clamp_min(0).sqrt().item()
