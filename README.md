# Audio Forensics — Speaker Profile Identification

A web app for **forensic speaker profiling**: enroll known speakers, then
**identify** (1:N) or **verify** (1:1) a questioned audio sample against them,
and produce a structured forensic report.

It uses **self-supervised pretrained transformers** as speaker embedding
extractors — the current state of the art for speaker/paralinguistic tasks. By
default it uses **WavLM** (`microsoft/wavlm-base-plus-sv`, fine-tuned for
speaker verification) as a **frozen feature extractor**, so it works on CPU with
no training required. For multilingual data (e.g. 22 Indian languages), you can
fine-tune **XLS-R** offline on a GPU with the included script and plug it in.

```
  audio in ──▶ decode/resample (16 kHz mono) ──▶ WavLM embedding (L2-norm)
                                                      │
        enrolled speaker prototypes ◀── cosine ──────┤
                                                      ▼
                                    ranked matches + forensic report
```

## Features

- **Enroll** speakers from uploaded files or live mic recording (multiple
  samples per speaker → averaged prototype).
- **Identify (1:N)**: rank all enrolled speakers by cosine similarity and emit a
  forensic report (decision band, confidence, top-2 margin warnings, provenance
  fingerprint).
- **Verify (1:1)**: score a sample against one speaker vs. a threshold.
- **Speaker profile (acoustic screening)**: estimate gender and age band from a
  single clip, with the underlying acoustic measurements (F0, jitter, HNR,
  formants F1–F3, spectral centroid, syllable rate, voiced fraction). The
  default `heuristic` backend is a transparent, deterministic mapping from the
  acoustics — clearly labelled as a *screening baseline*, not a trained model.
  Train the multi-task CNN offline and set `PROFILE_BACKEND=cnn` to swap it in.
- **Spectrogram + waveform** rendering for visual inspection.
- **Pluggable embedding backend**: `wavlm` (default, SOTA) or `dummy`
  (deterministic, no model download — used for CI/tests/offline demos).
- FastAPI backend + zero-build static frontend.

## Quickstart

### Option A — full app with WavLM (recommended)

```bash
python -m venv .venv && source .venv/bin/activate
# CPU-only torch (skip the index-url if you have a CUDA build):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# ffmpeg is needed to decode browser recordings (webm/opus), mp3, m4a, ...
#   Ubuntu: sudo apt-get install -y ffmpeg libsndfile1

uvicorn backend.main:app --reload --port 8000
```

Open http://localhost:8000 — the frontend is served by the same server.

The first request downloads the WavLM weights (~360 MB) from HuggingFace.

### Option B — no model download (dummy backend)

Great for trying the UI/flow or running offline:

```bash
pip install -r requirements-ci.txt
EMBEDDER_BACKEND=dummy uvicorn backend.main:app --port 8000
```

## Configuration (environment variables)

| Variable             | Default                          | Description                                  |
|----------------------|----------------------------------|----------------------------------------------|
| `EMBEDDER_BACKEND`   | `wavlm`                          | `wavlm` or `dummy`                           |
| `PROFILE_BACKEND`    | `heuristic`                      | `heuristic` (DSP baseline) or `cnn`          |
| `PROFILE_MODEL_DIR`  | —                                | Trained CNN dir (required for `cnn`)         |
| `WAVLM_MODEL`        | `microsoft/wavlm-base-plus-sv`   | HF model id for the WavLM backend            |
| `XLSR_MODEL`         | `facebook/wav2vec2-xls-r-300m`   | Base model for offline fine-tuning           |
| `AF_SAMPLE_RATE`     | `16000`                          | Target sample rate (Hz)                      |
| `AF_DATA_DIR`        | `data`                           | Where the SQLite DB lives                    |
| `AF_DB_PATH`         | `<data>/speakers.db`             | SQLite path                                  |
| `AF_MATCH_THRESHOLD` | `0.86`                           | Cosine threshold for same-speaker decision   |
| `AF_MAX_UPLOAD_BYTES`| `52428800`                       | Max upload size (50 MB)                       |

> The threshold is backend-dependent. Calibrate it on your own labeled data
> (e.g. pick the equal-error-rate operating point) before relying on decisions.

## API

| Method | Path                      | Body (multipart)                | Returns                          |
|--------|---------------------------|---------------------------------|----------------------------------|
| GET    | `/api/health`             | —                               | model + config status            |
| GET    | `/api/speakers`           | —                               | enrolled speakers                |
| POST   | `/api/speakers/enroll`    | `name`, `metadata?`, `file`     | enrollment result                |
| DELETE | `/api/speakers/{id}`      | —                               | deletion result                  |
| POST   | `/api/identify`           | `file`, `top_k?`                | ranked matches + forensic report |
| POST   | `/api/verify`             | `speaker_id`, `file`            | 1:1 score + decision             |
| POST   | `/api/profile`            | `file`                          | gender/age + acoustic profile    |
| POST   | `/api/spectrogram`        | `file`                          | `image/png`                      |

Example:

```bash
curl -F name=SuspectA -F file=@ref.wav http://localhost:8000/api/speakers/enroll
curl -F file=@questioned.wav http://localhost:8000/api/identify
```

## Fine-tuning XLS-R on your data (GPU)

For multilingual data with limited labels, fine-tune XLS-R offline and then
serve the resulting encoder as the embedding backend.

```bash
python scripts/finetune_xlsr.py \
  --manifest data/train.csv \
  --val-manifest data/val.csv \
  --model facebook/wav2vec2-xls-r-300m \
  --epochs 10 --batch-size 8 --output-dir runs/xlsr-speaker
```

Manifest CSV (`path,speaker` header):

```csv
path,speaker
/data/spk001/utt1.wav,spk001
/data/spk002/utt7.wav,spk002
```

The script saves a fine-tuned encoder + classification head + label map under
`--output-dir`. See the module docstring for `--freeze-encoder` and other flags.

## Training the gender/age profile CNN (GPU)

The profile feature ships with a transparent acoustic-heuristic baseline so it
works on CPU today. To replace it with a trained multi-task CNN (shared log-mel
backbone, one head per attribute):

```bash
python scripts/train_profile_cnn.py \
  --manifest data/profile_train.csv \
  --epochs 30 --batch-size 16 --output-dir runs/profile-cnn
```

Manifest CSV (`path,gender,age_band[,speaker]` header):

```csv
path,gender,age_band,speaker
/data/utt1.wav,male,18-30,spk001
/data/utt2.wav,female,45+,spk002
```

The optional `speaker`/`language` column keeps groups disjoint between train and
test in the reported cross-validation (the "leak" column shows how much a naive
random split would over-state each score). The script exports `model.pt`,
`labels.json`, and `metrics.json`; serve them with:

```bash
PROFILE_BACKEND=cnn PROFILE_MODEL_DIR=runs/profile-cnn uvicorn backend.main:app --port 8000
```

## Development

```bash
pip install -r requirements-ci.txt
ruff check .
pytest
```

Tests run with `EMBEDDER_BACKEND=dummy`, so they need no model downloads and run
in seconds. CI (GitHub Actions) runs lint + tests on every PR.

## Forensic disclaimer

This tool provides **decision support only**. Automated speaker comparison is
probabilistic and sensitive to channel, noise, language, and duration. Outputs
are **not** a definitive forensic identification and should be reviewed by a
qualified examiner.
