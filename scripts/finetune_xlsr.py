"""Offline fine-tuning of XLS-R / WavLM for speaker classification.

Run this on a GPU box with your labeled, multilingual (e.g. 22 Indian
languages) speaker dataset. It fine-tunes a wav2vec2 XLS-R encoder with a
mean-pooled classification head over speaker labels. The resulting encoder can
then be exported and used as a frozen embedding backend in the web app.

This is a self-contained training script (not imported by the web app). It is
intentionally dependency-heavy (torch + transformers + torchaudio) and is meant
to be invoked manually, e.g.::

    python scripts/finetune_xlsr.py \
        --manifest data/train.csv \
        --val-manifest data/val.csv \
        --model facebook/wav2vec2-xls-r-300m \
        --epochs 10 --batch-size 8 --output-dir runs/xlsr-speaker

Manifest CSV format (header required)::

    path,speaker
    /data/spk001/utt1.wav,spk001
    /data/spk002/utt7.wav,spk002

Notes
-----
* Freeze the feature extractor (CNN front-end) for stability on small data.
* Use ``--freeze-encoder`` to train only the head (fast, good when data is tiny).
* For verification/identification downstream, you usually want the pooled
  encoder output as an embedding rather than the classifier logits.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Args:
    manifest: Path
    val_manifest: Path | None
    model: str
    epochs: int
    batch_size: int
    lr: float
    sample_rate: int
    max_seconds: float
    freeze_encoder: bool
    output_dir: Path


def parse_args(argv: list[str] | None = None) -> Args:
    p = argparse.ArgumentParser(description="Fine-tune XLS-R/WavLM for speaker ID.")
    p.add_argument("--manifest", type=Path, required=True, help="Training manifest CSV (path,speaker).")
    p.add_argument("--val-manifest", type=Path, default=None, help="Optional validation manifest CSV.")
    p.add_argument("--model", type=str, default="facebook/wav2vec2-xls-r-300m")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--max-seconds", type=float, default=8.0)
    p.add_argument("--freeze-encoder", action="store_true", help="Train only the classifier head.")
    p.add_argument("--output-dir", type=Path, default=Path("runs/xlsr-speaker"))
    ns = p.parse_args(argv)
    return Args(
        manifest=ns.manifest,
        val_manifest=ns.val_manifest,
        model=ns.model,
        epochs=ns.epochs,
        batch_size=ns.batch_size,
        lr=ns.lr,
        sample_rate=ns.sample_rate,
        max_seconds=ns.max_seconds,
        freeze_encoder=ns.freeze_encoder,
        output_dir=ns.output_dir,
    )


def read_manifest(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "path" not in reader.fieldnames or "speaker" not in reader.fieldnames:
            raise ValueError("Manifest must have a header with 'path' and 'speaker' columns.")
        for row in reader:
            rows.append((row["path"], row["speaker"]))
    if not rows:
        raise ValueError(f"Manifest {path} is empty.")
    return rows


def build_label_map(rows: list[tuple[str, str]]) -> dict[str, int]:
    labels = sorted({spk for _, spk in rows})
    return {spk: i for i, spk in enumerate(labels)}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # Heavy deps are imported lazily so `--help` and unit tests work without them.
    import torch  # noqa: PLC0415
    import torchaudio  # noqa: PLC0415
    from torch.utils.data import DataLoader, Dataset  # noqa: PLC0415
    from transformers import AutoFeatureExtractor, Wav2Vec2Model  # noqa: PLC0415

    train_rows = read_manifest(args.manifest)
    label_map = build_label_map(train_rows)
    num_classes = len(label_map)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[xlsr] {len(train_rows)} utterances, {num_classes} speakers, device={device}")

    feature_extractor = AutoFeatureExtractor.from_pretrained(args.model)
    encoder = Wav2Vec2Model.from_pretrained(args.model)
    if args.freeze_encoder:
        for param in encoder.parameters():
            param.requires_grad = False
    encoder.freeze_feature_encoder()

    class SpeakerDataset(Dataset):
        def __init__(self, rows: list[tuple[str, str]]):
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            path, spk = self.rows[idx]
            wav, sr = torchaudio.load(path)
            wav = wav.mean(dim=0)
            if sr != args.sample_rate:
                wav = torchaudio.functional.resample(wav, sr, args.sample_rate)
            max_len = int(args.max_seconds * args.sample_rate)
            wav = wav[:max_len]
            return wav.numpy(), label_map[spk]

    def collate(batch):
        waves = [b[0] for b in batch]
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
        inputs = feature_extractor(
            waves, sampling_rate=args.sample_rate, return_tensors="pt", padding=True
        )
        return inputs, labels

    class SpeakerNet(torch.nn.Module):
        def __init__(self, base: Wav2Vec2Model, n_classes: int):
            super().__init__()
            self.base = base
            hidden = base.config.hidden_size
            self.head = torch.nn.Sequential(
                torch.nn.Linear(hidden, hidden),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(hidden, n_classes),
            )

        def embed(self, **inputs) -> torch.Tensor:
            out = self.base(**inputs).last_hidden_state
            return out.mean(dim=1)

        def forward(self, **inputs) -> torch.Tensor:
            return self.head(self.embed(**inputs))

    model = SpeakerNet(encoder, num_classes).to(device)
    loader = DataLoader(
        SpeakerDataset(train_rows), batch_size=args.batch_size, shuffle=True, collate_fn=collate
    )
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    model.train()
    for epoch in range(args.epochs):
        running = 0.0
        for inputs, labels in loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            optim.zero_grad()
            logits = model(**inputs)
            loss = loss_fn(logits, labels)
            loss.backward()
            optim.step()
            running += float(loss.item())
        print(f"[xlsr] epoch {epoch + 1}/{args.epochs} loss={running / max(1, len(loader)):.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(args.output_dir / "encoder")
    feature_extractor.save_pretrained(args.output_dir / "encoder")
    torch.save(model.head.state_dict(), args.output_dir / "head.pt")
    with (args.output_dir / "labels.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["speaker", "index"])
        for spk, idx in label_map.items():
            writer.writerow([spk, idx])
    print(f"[xlsr] saved fine-tuned encoder + head to {args.output_dir}")


if __name__ == "__main__":
    main()
