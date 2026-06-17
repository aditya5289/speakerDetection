"""Offline training of the multi-task gender/age profile CNN.

Run this on a GPU box with your labelled, multilingual dataset to replace the
default heuristic profile estimator with a trained model. It trains a single
convolutional backbone over log-mel spectrograms with two classification heads
(gender and age band), then exports a TorchScript model plus its labels and
reference cross-validation metrics. Point the web app at the output with
``PROFILE_BACKEND=cnn`` and ``PROFILE_MODEL_DIR=<output-dir>``.

Example::

    python scripts/train_profile_cnn.py \
        --manifest data/profile_train.csv \
        --epochs 30 --batch-size 16 --output-dir runs/profile-cnn

Manifest CSV format (header required)::

    path,gender,age_band,speaker
    /data/utt1.wav,male,18-30,spk001
    /data/utt2.wav,female,45+,spk002

The optional ``speaker`` column (and/or ``language``) is used as the grouping
key so the reported cross-validation keeps speakers/languages disjoint between
train and test. The "leak" column quantifies how much a naive random split
would over-state each score.

Outputs (in ``--output-dir``):
    model.pt       TorchScript module: (B,1,n_mels,T) -> (gender_logits, age_logits)
    labels.json    {"gender": [...], "age": [...]}
    metrics.json   [{"task","accuracy","baseline","leak"}, ...]
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Args:
    manifest: Path
    epochs: int
    batch_size: int
    lr: float
    sample_rate: int
    max_seconds: float
    n_mels: int
    folds: int
    output_dir: Path


def parse_args(argv: list[str] | None = None) -> Args:
    p = argparse.ArgumentParser(description="Train multi-task gender/age profile CNN.")
    p.add_argument("--manifest", type=Path, required=True, help="Manifest CSV (path,gender,age_band[,speaker]).")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--max-seconds", type=float, default=6.0)
    p.add_argument("--n-mels", type=int, default=64)
    p.add_argument("--folds", type=int, default=5, help="Grouped CV folds for reference metrics.")
    p.add_argument("--output-dir", type=Path, default=Path("runs/profile-cnn"))
    ns = p.parse_args(argv)
    return Args(
        manifest=ns.manifest,
        epochs=ns.epochs,
        batch_size=ns.batch_size,
        lr=ns.lr,
        sample_rate=ns.sample_rate,
        max_seconds=ns.max_seconds,
        n_mels=ns.n_mels,
        folds=ns.folds,
        output_dir=ns.output_dir,
    )


@dataclass
class Row:
    path: str
    gender: str
    age_band: str
    group: str


def read_manifest(path: Path) -> list[Row]:
    rows: list[Row] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        required = {"path", "gender", "age_band"}
        if not required.issubset(fields):
            raise ValueError("Manifest must have a header with 'path', 'gender', 'age_band' columns.")
        for i, row in enumerate(reader):
            group = row.get("speaker") or row.get("language") or f"row{i}"
            rows.append(Row(path=row["path"], gender=row["gender"], age_band=row["age_band"], group=group))
    if not rows:
        raise ValueError(f"Manifest {path} is empty.")
    return rows


def build_label_map(values: list[str]) -> dict[str, int]:
    return {v: i for i, v in enumerate(sorted(set(values)))}


def majority_baseline(labels: list[int], n_classes: int) -> float:
    counts = [0] * n_classes
    for y in labels:
        counts[y] += 1
    return max(counts) / len(labels) if labels else 0.0


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # Heavy deps imported lazily so `--help`, read_manifest, and unit tests work
    # without torch installed.
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import torchaudio  # noqa: PLC0415
    from torch.utils.data import DataLoader, Dataset  # noqa: PLC0415

    rows = read_manifest(args.manifest)
    gender_map = build_label_map([r.gender for r in rows])
    age_map = build_label_map([r.age_band for r in rows])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[profile] {len(rows)} clips · gender={list(gender_map)} · age={list(age_map)} · device={device}")

    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=args.sample_rate, n_fft=400, hop_length=160, n_mels=args.n_mels
    )

    def load_logmel(path: str) -> torch.Tensor:
        wav, sr = torchaudio.load(path)
        wav = wav.mean(dim=0, keepdim=True)
        if sr != args.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, args.sample_rate)
        wav = wav[:, : int(args.max_seconds * args.sample_rate)]
        return torch.log(mel_tf(wav) + 1e-6)  # (1, n_mels, T)

    class ProfileDataset(Dataset):
        def __init__(self, items: list[Row]):
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int):
            r = self.items[idx]
            return load_logmel(r.path), gender_map[r.gender], age_map[r.age_band]

    def collate(batch):
        max_t = max(b[0].shape[-1] for b in batch)
        feats = torch.stack([
            torch.nn.functional.pad(b[0], (0, max_t - b[0].shape[-1])) for b in batch
        ])  # (B, 1, n_mels, T)
        g = torch.tensor([b[1] for b in batch], dtype=torch.long)
        a = torch.tensor([b[2] for b in batch], dtype=torch.long)
        return feats, g, a

    class ProfileCNN(torch.nn.Module):
        def __init__(self, n_gender: int, n_age: int):
            super().__init__()
            self.backbone = torch.nn.Sequential(
                torch.nn.Conv2d(1, 32, 3, padding=1), torch.nn.BatchNorm2d(32), torch.nn.ReLU(),
                torch.nn.MaxPool2d(2),
                torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.BatchNorm2d(64), torch.nn.ReLU(),
                torch.nn.MaxPool2d(2),
                torch.nn.Conv2d(64, 128, 3, padding=1), torch.nn.BatchNorm2d(128), torch.nn.ReLU(),
                torch.nn.AdaptiveAvgPool2d(1),
            )
            self.gender_head = torch.nn.Linear(128, n_gender)
            self.age_head = torch.nn.Linear(128, n_age)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.backbone(x).flatten(1)
            return self.gender_head(h), self.age_head(h)

    def train_model(train_rows: list[Row], epochs: int) -> ProfileCNN:
        model = ProfileCNN(len(gender_map), len(age_map)).to(device)
        loader = DataLoader(ProfileDataset(train_rows), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        model.train()
        for epoch in range(epochs):
            running = 0.0
            for feats, g, a in loader:
                feats, g, a = feats.to(device), g.to(device), a.to(device)
                optim.zero_grad()
                gl, al = model(feats)
                loss = loss_fn(gl, g) + loss_fn(al, a)
                loss.backward()
                optim.step()
                running += float(loss.item())
            print(f"[profile] epoch {epoch + 1}/{epochs} loss={running / max(1, len(loader)):.4f}")
        return model

    @torch.no_grad()
    def evaluate(model: ProfileCNN, test_rows: list[Row]) -> tuple[float, float]:
        model.eval()
        loader = DataLoader(ProfileDataset(test_rows), batch_size=args.batch_size, collate_fn=collate)
        g_correct = a_correct = total = 0
        for feats, g, a in loader:
            feats = feats.to(device)
            gl, al = model(feats)
            g_correct += int((gl.argmax(-1).cpu() == g).sum())
            a_correct += int((al.argmax(-1).cpu() == a).sum())
            total += len(g)
        return (g_correct / total, a_correct / total) if total else (0.0, 0.0)

    def grouped_cv(seed: int) -> tuple[float, float]:
        groups = sorted({r.group for r in rows})
        rng = np.random.default_rng(seed)
        rng.shuffle(groups)
        chunks = np.array_split(groups, min(args.folds, len(groups)))
        g_accs, a_accs = [], []
        for chunk in chunks:
            held = set(chunk.tolist())
            test = [r for r in rows if r.group in held]
            train = [r for r in rows if r.group not in held]
            if not test or not train:
                continue
            m = train_model(train, max(1, args.epochs // 2))
            ga, aa = evaluate(m, test)
            g_accs.append(ga)
            a_accs.append(aa)
        return (float(np.mean(g_accs)), float(np.mean(a_accs))) if g_accs else (0.0, 0.0)

    def random_cv(seed: int) -> tuple[float, float]:
        rng = np.random.default_rng(seed)
        idx = np.arange(len(rows))
        rng.shuffle(idx)
        chunks = np.array_split(idx, args.folds)
        g_accs, a_accs = [], []
        for chunk in chunks:
            held = set(chunk.tolist())
            test = [rows[i] for i in range(len(rows)) if i in held]
            train = [rows[i] for i in range(len(rows)) if i not in held]
            if not test or not train:
                continue
            m = train_model(train, max(1, args.epochs // 2))
            ga, aa = evaluate(m, test)
            g_accs.append(ga)
            a_accs.append(aa)
        return (float(np.mean(g_accs)), float(np.mean(a_accs))) if g_accs else (0.0, 0.0)

    print("[profile] computing grouped (speaker/language-disjoint) cross-validation...")
    g_grouped, a_grouped = grouped_cv(seed=0)
    print("[profile] computing naive random-split cross-validation (for leak estimate)...")
    g_random, a_random = random_cv(seed=0)

    gender_baseline = majority_baseline([gender_map[r.gender] for r in rows], len(gender_map))
    age_baseline = majority_baseline([age_map[r.age_band] for r in rows], len(age_map))
    metrics = [
        {
            "task": "gender",
            "accuracy": f"{g_grouped * 100:.1f}%",
            "baseline": f"{gender_baseline * 100:.1f}%",
            "leak": f"+{max(0.0, g_random - g_grouped) * 100:.1f}%",
        },
        {
            "task": "age",
            "accuracy": f"{a_grouped * 100:.1f}%",
            "baseline": f"{age_baseline * 100:.1f}%",
            "leak": f"+{max(0.0, a_random - a_grouped) * 100:.1f}%",
        },
    ]

    print("[profile] training final model on all data...")
    final = train_model(rows, args.epochs)
    final.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, 1, args.n_mels, 32, device=device)
    scripted = torch.jit.trace(final, example)
    scripted.save(str(args.output_dir / "model.pt"))
    (args.output_dir / "labels.json").write_text(
        json.dumps({"gender": list(gender_map), "age": list(age_map)}, indent=2)
    )
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[profile] saved model + labels + metrics to {args.output_dir}")
    print(f"[profile] metrics: {metrics}")


if __name__ == "__main__":
    main()
