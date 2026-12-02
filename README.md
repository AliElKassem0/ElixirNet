# ElixirNet

Learning to play *Clash Royale* from match recordings. ElixirNet detects every
unit on the field, reconstructs the card placements each player made, and trains
a policy that imitates expert card choice and placement.

<p align="center">
  <img src="assets/demo_frame.png" width="360" alt="Detector output on a match frame">
</p>

> Not affiliated with, endorsed, or sponsored by Supercell. *Clash Royale* is a
> trademark of Supercell. This is a personal research project and never
> interacts with the live game.

## Pipeline

```
frames ──► detector ──► unit positions ──► move extraction ──► policy
           YOLO11n                          card, side, tile    card + placement
```

| Stage | Module | Description |
|---|---|---|
| Detection | `elixirnet.detection` | YOLO11n trained on 155 unit, tower and HUD classes |
| Moves | `elixirnet.moves` | Turns per-frame detections into a log of card placements |
| Policy | `elixirnet.policy` | Predicts the card an expert plays and where, from board state, elixir and hand |

## Results

| Model | Metric | Score | Baseline |
|---|---|---|---|
| Detector | mAP50 | **0.827** | |
| Detector | mAP50-95 | 0.61 | |
| Card choice (10 cards) | top-3 accuracy | **0.73** | 0.10 (chance) |
| Card choice | top-1 accuracy | 0.28 | 0.10 (chance) |
| Placement | mean tile error | **5.63** | 6.19 (per-card mean) |

Common units (towers, Musketeer, Hog Rider, Ice Golem, Skeletons) reach
0.88–1.00 AP; rare cards with few training examples are much weaker.

Card choice is usually not a single right answer, since several plays can be
reasonable in a given state, so top-3 accuracy is the more meaningful number.
The placement model only beats the per-card baseline once elixir and hand are
included as features.

**Domain gap.** The detector is trained on phone recordings. On 480p esports
broadcasts (different skins, overlays, lower resolution) accuracy drops sharply,
with misclassified towers and missed small troops. Closing that gap would need
fine-tuning on broadcast frames.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Datasets go in `data/`:

```bash
git clone https://github.com/wty-yy/Clash-Royale-Detection-Dataset data/Clash-Royale-Detection-Dataset
git clone https://github.com/wty-yy/Clash-Royale-Replay-Dataset data/Clash-Royale-Replay-Dataset
```

All commands are run from the repository root.

## Usage

### Detector

```bash
python -m elixirnet.detection.convert_katacr
yolo detect train data=data/yolo/cr.yaml model=yolo11n.pt epochs=50 imgsz=896 device=mps name=cr_v1
```

### Policy

```bash
python -m elixirnet.policy.build_replay_dataset
python -m elixirnet.policy.train
```

The replay set yields about 15k state/action pairs from 347 matches.

### Move extraction

```bash
python -m elixirnet.moves.extract_moves \
  --frames data/Clash-Royale-Detection-Dataset/images/part2/OYASSU_20210528_episodes/1 \
  --source model
```

Use `--source labels` to run on ground-truth annotations instead of detector output.
To work from your own recordings, put them in `data/raw_videos/` and run
`python -m elixirnet.moves.extract_frames` first.

### Demo video

```bash
python -m elixirnet.detection.annotate \
  --frames data/Clash-Royale-Detection-Dataset/images/part2/OYASSU_20210528_episodes/1 \
  --out demo.mp4
```

Pass `--video <file>` (optionally with `--crop x1,y1,x2,y2`) to annotate a video instead.

## Project structure

```
elixirnet/
├── common.py                    paths, arena grid, class-name helpers
├── detection/
│   ├── convert_katacr.py        KataCR labels -> YOLO dataset
│   └── annotate.py              draw detections on frames or video
├── moves/
│   ├── extract_frames.py        sample frames from recordings
│   └── extract_moves.py         detections -> card placement log
└── policy/
    ├── model.py                 MLP and training utilities
    ├── build_replay_dataset.py  expert replays -> state/action pairs
    └── train.py                 card and placement models
assets/                          demo video and frame
```

## Stack

Python, PyTorch (MPS), Ultralytics YOLO11, OpenCV, NumPy. Trained on an Apple
M5 MacBook Pro; the detector took about 6 hours.

## Acknowledgements

Built on the datasets and research from **wty-yy (KataCR)**:

- [Clash-Royale-Detection-Dataset](https://github.com/wty-yy/Clash-Royale-Detection-Dataset) (MIT)
- [Clash-Royale-Replay-Dataset](https://github.com/wty-yy/Clash-Royale-Replay-Dataset) (no license specified; used for non-commercial research)
- *Playing Non-Embedded Card-Based Games with Reinforcement Learning* (arXiv:2504.04783)

Detector architecture: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics).

## Roadmap

- Read elixir and hand directly from footage (OCR and a hand-slot classifier) so the full pipeline runs on any recording
- Fine-tune the detector on broadcast frames
- Move from imitation learning to offline RL using the per-step rewards in the replay data
- Train on more decks; the current policy has only seen two archetypes
