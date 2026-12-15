import json
import math

import torch

from main_gradient import classification_ntk, parse_args, prepare
from utils import MKMMD, write_artifact


def ntk_term(kernel, residual, damping=1e-4):
    regularized = kernel.double().clone()
    regularized.diagonal().add_(damping)
    residual = residual.double()
    solution = torch.linalg.solve(regularized, residual)
    return math.sqrt((residual @ solution).item() / len(residual))


def calculate_valuation_terms(embeddings, is_real, residual, kernel, discrepancy):
    """Return the four terms of Eq. (4) for one contributor."""
    n = len(residual)
    if residual.shape != (n,) or kernel.shape != (n, n) or len(embeddings) != n or not n:
        raise ValueError("Expected one residual, kernel row and embedding per example")
    if is_real.dtype != torch.bool or is_real.shape != (n,):
        raise ValueError("is_real must be a Boolean vector with one entry per example")
    pi = is_real.sum().item() / n
    mmd = 0.0
    for mask in (is_real, ~is_real):
        source = embeddings[mask]
        if len(source):
            mmd += len(source) / n * discrepancy(source)
    return {
        "loss": 0.5 * residual.square().mean().item(),
        "mmd": mmd,
        "ntk": ntk_term(kernel, residual),
        "sample_complexity": math.sqrt(max(pi, 1 - pi) / n),
    }


def main():
    (embeddings, inputs, logits), n_valid, contributors, run, device = prepare(parse_args())
    discrepancy = MKMMD(embeddings[:n_valid].to(device))
    results = {}
    for name, (rows, labels, is_real) in contributors.items():
        residual, kernel = classification_ntk(
            inputs[rows].to(device), logits[rows].to(device), torch.tensor(labels, device=device)
        )
        terms = calculate_valuation_terms(
            embeddings[rows].to(device), torch.tensor(is_real, device=device), residual, kernel, discrepancy
        )
        results[name] = terms
        print(f"Contributor {name}: {terms}")
    write_artifact(run / "scores.json", lambda file: file.write(
        json.dumps(results, indent=2, allow_nan=False).encode() + b"\n"
    ))


if __name__ == "__main__":
    main()
