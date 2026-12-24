import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from data import LANGUAGES, Batch, load_data


class LanguageNet(nn.Module):
    def __init__(self, architecture: str) -> None:
        super().__init__()
        self.embedding = nn.Embedding(258, 32, padding_idx=0)
        self.stem = nn.Conv1d(32, 64, 5, stride=2, padding=2)
        if architecture == "cnn":
            self.encoder = nn.Sequential(
                nn.Conv1d(64, 64, 5, padding=2),
                nn.GELU(),
                nn.Conv1d(64, 64, 3, padding=1),
                nn.GELU(),
            )
        else:
            self.encoder = nn.GRU(64, 32, batch_first=True, bidirectional=True)
        self.head = nn.Linear(128, len(LANGUAGES))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        length = (tokens.ne(0).sum(1) + 1) // 2
        features = F.gelu(self.stem(self.embedding(tokens).transpose(1, 2)))
        mask = torch.arange(features.size(2), device=tokens.device) < length[:, None]
        features = features.masked_fill(~mask[:, None], 0)
        if isinstance(self.encoder, nn.GRU):
            packed = nn.utils.rnn.pack_padded_sequence(
                features.transpose(1, 2),
                length.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            encoded, _ = self.encoder(packed)
            sequence, _ = nn.utils.rnn.pad_packed_sequence(
                encoded,
                batch_first=True,
                total_length=features.size(2),
            )
            features = sequence.transpose(1, 2)
        else:
            features = self.encoder(features)
        mean = (features * mask[:, None]).sum(2) / length[:, None]
        peak = features.masked_fill(~mask[:, None], -torch.inf).amax(2)
        return self.head(torch.cat([mean, peak], dim=1))


def make_optimizer(model: LanguageNet, depth: int, lr: float) -> torch.optim.AdamW:
    modules = [model.head, model.encoder, nn.ModuleList([model.stem, model.embedding])]
    groups = []
    for level, module in enumerate(modules):
        module.requires_grad_(level < depth)
        if level < depth:
            groups.append({"params": module.parameters(), "lr": lr * 0.6**level})
    return torch.optim.AdamW(groups, weight_decay=0.005)


@torch.inference_mode()
def predict(model: LanguageNet, tokens: torch.Tensor) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x) for x in tokens.split(128)])


def metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    count = len(LANGUAGES)
    pred = logits.argmax(1)
    cm = torch.bincount(count * labels + pred, minlength=count * count).view(
        count, count
    )
    return {
        "accuracy": float((pred == labels).float().mean()),
        "macro_f1": float((2 * cm.diag() / (cm.sum(0) + cm.sum(1))).mean()),
        "loss": float(F.cross_entropy(logits, labels)),
    }


def train_epoch(
    model: LanguageNet, optimizer: torch.optim.Optimizer, data: Batch, noise: float
) -> None:
    model.train()
    tokens, labels = data
    for indices in torch.randperm(len(labels)).split(64):
        x = tokens[indices]
        if noise:
            mask = (torch.rand(x.shape) < noise) & x.ne(0)
            x = x.masked_fill(mask, 1)
        optimizer.zero_grad()
        F.cross_entropy(model(x), labels[indices]).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()


def train_stage(
    model: LanguageNet,
    train: Batch,
    valid: Batch,
    depth: int,
    lr: float,
    noise: float,
    epochs: int,
) -> list[dict]:
    optimizer = make_optimizer(model, depth, lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=1,
        factor=0.5,
    )
    best_loss = float("inf")
    history = []
    for _ in range(epochs):
        rates = [group["lr"] for group in optimizer.param_groups]
        train_epoch(model, optimizer, train, noise)
        scores = metrics(predict(model, valid[0]), valid[1])
        history.append(dict(lr=rates, mask_rate=noise, **scores))
        scheduler.step(scores["loss"])
        if scores["loss"] < best_loss:
            best_loss = scores["loss"]
            best_weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    return history


def select_extra_batches(
    model: LanguageNet, labeled: Batch, pool: torch.Tensor, seed: int
) -> dict[str, Batch]:
    confidence, guesses = predict(model, pool).softmax(1).max(1)
    selected = confidence >= 0.90
    count = int(selected.sum())
    generator = torch.Generator().manual_seed(seed)
    repeats = torch.randint(len(labeled[1]), (count,), generator=generator)
    return {
        "supervised": (labeled[0][repeats], labeled[1][repeats]),
        "pseudo": (pool[selected], guesses[selected]),
    }


def experiment(name: str, root: Path, seed: int) -> dict:
    torch.manual_seed(seed)
    source, labeled, pool, valid, test = load_data(root, seed)
    model = LanguageNet(name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(10):
        train_epoch(model, optimizer, source, 0.02)

    history = {}
    for depth, noise, epochs in [(1, 0.01, 3), (2, 0.04, 5), (3, 0.08, 7)]:
        history[f"depth_{depth}"] = train_stage(
            model,
            labeled,
            valid,
            depth,
            0.003,
            noise,
            epochs,
        )
    extra_batches = select_extra_batches(model, labeled, pool, seed)
    results = {}
    for arm, (texts, labels) in extra_batches.items():
        student = copy.deepcopy(model)
        torch.manual_seed(seed + 1)
        train = torch.cat([labeled[0], texts]), torch.cat([labeled[1], labels])
        history[arm] = train_stage(student, train, valid, 3, 0.0015, 0.10, 5)
        results[arm] = metrics(predict(student, test[0]), test[1])

    return {
        "sizes": {
            "source": len(source[1]),
            "labeled": len(labeled[1]),
            "pool": len(pool),
            "validation": len(valid[1]),
            "test": len(test[1]),
        },
        "pseudo_per_class": torch.bincount(
            extra_batches["pseudo"][1], minlength=len(LANGUAGES)
        ).tolist(),
        "test": results,
        "validation_by_epoch": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locale", type=Path, default=Path("/usr/share/locale"))
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    results = {}
    for name in ("cnn", "bigru"):
        results[name] = experiment(name, args.locale, args.seed)
        print(name, results[name]["test"], flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
