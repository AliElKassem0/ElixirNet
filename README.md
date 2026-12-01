# ElixirNet

A vision-based AI that learns to play *Clash Royale* from match recordings. It
watches a match, recognizes every unit on the field, reconstructs what each
player did, and learns to imitate a pro's card choices and placements.

> Not affiliated with, endorsed, or sponsored by Supercell. *Clash Royale* is a
> trademark of Supercell. This is a personal machine-learning project built for
> learning and portfolio purposes. It is never connected to the live game.

## What it does

The project is a full pipeline from raw match frames to a decision model:

```
match frames ──► detector ──► per-frame units ──► move extractor ──► decision model
   (eyes)      (YOLO11n)        (positions)        (card + where)     (imitation)
```

1. **Eyes** — an object detector finds and labels all 155 unit/tower/HUD types in a frame.
2. **Moves** — tracks appearances across frames to log every card placement (card, side, tile, time).
3. **Brain** — an imitation model that, given the board + elixir + hand, predicts which card a pro plays and where.
4. **Demo** — overlays the detector's output on a real match video.

## Results

| Component | Metric | Result | Baseline |
|---|---|---|---|
| Detector (YOLO11n, 155 classes) | mAP50 | **0.827** | — |
| Detector | mAP50-95 | 0.61 | — |
| Decision – card choice (10 cards) | top-3 accuracy | **0.73** | 0.10 random |
| Decision – card choice | top-1 accuracy | 0.28 | 0.10 random |
| Decision – placement | mean tile error | **5.63** | 6.19 (per-card average) |

Honest reading of these numbers:

- The **detector is strong** and the core win of the project. Common units
  (towers, Musketeer, Hog Rider, Ice Golem, Skeletons) score 0.88–1.00; rare
  cards with only a handful of examples score poorly, as expected.
- The **decision model works but is modest**. Card choice is inherently
  multi-optimal (several reasonable plays at any moment), so top-3 is the fair
  metric: the pro's actual card is in the model's top 3 picks ~73% of the time.
- Placement beats a "just use the card's usual spot" baseline only once elixir
  and hand are added as inputs — a concrete demonstration that those features
  carry the signal.

### Known limitation: domain gap

The detector is trained on **phone-recorded** footage. Run on a **480p esports
broadcast** (different card skins, overlays, lower resolution) it degrades badly
— misclassifying towers and missing small troops. Fixing this would require
fine-tuning on broadcast frames. This is a textbook domain-generalization gap and
is documented here rather than hidden.

## How to run

Setup (macOS, Apple Silicon):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision ultralytics opencv-python numpy
```

Train the detector (downloads the detection dataset first):

```bash
cd data && git clone https://github.com/wty-yy/Clash-Royale-Detection-Dataset && cd ..
python src/convert_katacr.py                      # KataCR labels -> YOLO format
yolo detect train data=data/yolo/cr.yaml model=yolo11n.pt epochs=50 imgsz=896 device=mps name=cr_v1
```

Build and train the decision model (downloads the replay dataset first):

```bash
cd data && git clone https://github.com/wty-yy/Clash-Royale-Replay-Dataset && cd ..
python src/build_dataset_rl.py                    # 347 replays -> ~15k state/action pairs
python src/train_rl.py                            # card head + position head
```

Make the demo video:

```bash
python src/annotate_frames.py \
  --frames data/Clash-Royale-Detection-Dataset/images/part2/OYASSU_20210528_episodes/1 \
  --weights runs/detect/cr_v1/weights/best.pt --out demo.mp4
```

## Project layout

```
src/
  extract_frames.py      video -> frames
  convert_katacr.py      KataCR detection labels -> YOLO format
  extract_moves.py       frames -> moves.csv (card placements)
  build_dataset.py       moves -> (board -> card) pairs        [v1, label-based]
  train_decision.py      MLP on the v1 dataset                  [data-starved]
  build_dataset_rl.py    replay trajectories -> state/action    [with elixir+hand]
  train_rl.py            card head + position head              [main decision model]
  annotate_frames.py     detector demo over a frame folder
  annotate_video.py      detector demo over a video (with arena crop)
```

## Tech stack

Python, PyTorch (Metal/MPS), Ultralytics YOLO11, OpenCV, NumPy. Developed on a
MacBook Pro (M5). Detector trained in ~6 h on the laptop GPU.

## Data & credits

This project builds directly on the open-source datasets and research of
**wty-yy (KataCR)**:

- [Clash-Royale-Detection-Dataset](https://github.com/wty-yy/Clash-Royale-Detection-Dataset) — MIT
- [Clash-Royale-Replay-Dataset](https://github.com/wty-yy/Clash-Royale-Replay-Dataset) — expert trajectories (no license stated; used here for personal research)
- Paper: *Playing Non-Embedded Card-Based Games with Reinforcement Learning* (arXiv:2504.04783)

Detector architecture from [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics).

## What I'd do next

- Read elixir and hand straight from phone footage (OCR + hand-slot classifier) to run the full pipeline on any recording.
- Fine-tune the detector on a few hundred broadcast frames to close the domain gap.
- Move from imitation to offline RL using the per-step rewards in the replay dataset.
- Collect more decks so the decision model generalizes beyond the two archetypes it was trained on.
