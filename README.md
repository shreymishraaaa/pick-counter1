# Bag counter

Counts sacks moved between a truck and a warehouse, from video, on a Mac with Apple Silicon.

> **Not ready for real deliveries yet.** The app works, but no available pretrained model detects industrial sacks reliably. Train a custom model on your own footage first (see "Train the bag model"). Counting accuracy on real loading footage has not been measured.

## Start

```bash
cd "/Users/shreymishra/GETI-Tech Team/bag-detection"
scripts/start.sh            # then open http://127.0.0.1:8000
```
Stop with Ctrl+C, then `scripts/db.sh stop`.

First-time setup on another Mac:
```bash
brew install postgresql@17 node
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_models.py
```

In the app: **Setup** > add a video or camera > draw the line or zones > create a delivery > **Start counting**. Review yellow events, then **Complete delivery**. A shortage is only declared at that point.

Live camera: **Setup** > **Camera** > **Use this camera**. The app checks the picture first and starts with a line down the middle, which you can redraw. Moved the camera? Press **Take new picture** and redraw the line.

CCTV: **CCTV / IP camera** needs the `rtsp://` address from the camera's manual or app. **Stream address** needs a direct video stream. YouTube and other web pages cannot be opened.

Webcam: macOS asks for camera permission for the program that started the server (Terminal or VS Code).

## Train the bag model

```bash
source .venv/bin/activate
python -m training.extract_frames videos/my_clips      # 1. pictures from videos
python -m training.prelabel                            # 2. optional draft labels
#    3. label by hand: see training/LABELLING.md
python -m training.split_dataset                       # 4. split by video
python -m training.train --model yolo26s.pt --imgsz 960 --batch 4
python -m training.validate --imgsz 960 --weights runs/bags/NAME/weights/best.pt
python -m training.checkpoints promote runs/bags/NAME/weights/best.pt
python -m training.evaluate_counting truth.json        # missed, duplicate and false counts
```
Restart the app afterwards; it uses `models/bag_best.pt` automatically. If the Mac gets hot or slow, use `training/colab/train_bags.ipynb` with `training/colab/bag_dataset.zip` (rebuild the zip with `python -m training.build_colab`). `training/import_roboflow.py` imports public sack datasets with your free Roboflow key; check each licence.

## How it works

| Folder | Job |
|---|---|
| `config/` | `settings.yaml` holds every threshold |
| `detection/` | Reads video (`sources.py`), finds people, bags and trucks (`detector.py`), optional body pose (`pose.py`) |
| `tracking/` | ByteTrack: gives each object an ID from frame to frame |
| `counting/` | Decides who carries which bag (`association.py`), which side a point is on (`geometry.py`) and when to count (`counter.py`) |
| `backend/` | FastAPI server, session thread, evidence files, totals |
| `database/` | PostgreSQL tables; private server on port 5440 |
| `frontend/` | React dashboard |
| `training/` | Everything needed to train and measure your own model |

**When is a bag counted?** Each physical bag remembers the side it came from. It is counted once it has been clearly on the other side for several frames, has really travelled, and was carried (or moved on a conveyor). It then belongs to the new side, so carrying it back counts in the reverse direction and jitter on the line does nothing. Doubtful cases become *pending* and are not in the totals until a person approves them.

**Both directions.** Loaded and unloaded bags are always counted separately. In a "Both directions" delivery they are added together and compared with the expected quantity; in a one-way delivery, bags going back are subtracted.

**After a crash**, the session appears in Setup as interrupted. Files continue from the last saved frame. Live cameras continue from now: bags moved while the app was down are not seen.

## Useful commands

```bash
scripts/db.sh start && .venv/bin/python -m pytest -q
.venv/bin/python scripts/run_video.py videos/x.mp4 --line 0.5,0,0.5,1 --out out.mp4
.venv/bin/python scripts/benchmark.py videos/x.mp4
cd frontend && npm run dev          # dashboard development, with the server running
cd frontend && npm run build        # needed after changing the dashboard
```

## Measured speed

MacBook Air M5, 1280x720 clip, whole engine, 60 frames per row (29 December 2026). Short runs: a fanless Mac may slow down over hours.

| Model | 640 | 960 | 1280 |
|---|---|---|---|
| yolo26n, MPS | 174 FPS | 121 | 81 |
| yolo26s, MPS | 97 | 59 | 35 |
| yoloe-26s (current default), MPS | 69 | 41 | 24 |
| yolo26n, CPU | 60 | 33 | 19 |

The complete app with drawing, evidence and database ran at about 37 FPS with yoloe-26s at 960.

## Put it on Render (free plan)

Create a free PostgreSQL database first, for example at neon.tech, and copy its connection address. In Render: **New** > **Blueprint** > choose this repository > enter `APP_PASSWORD` and `BAGCOUNT_DB_URL` (the address) > **Apply**. Sign in with any user name and that password.

The server uses `config/render.yaml` and `models/bag_best.onnx`, without PyTorch. After promoting a new model, run `python -m training.export_onnx` and push the new file. The free plan is a demo only: uploaded videos play many times slower than normal, uploaded videos and evidence pictures are lost on every restart, and webcams cannot be used.

## Limits

- The app runs one session at a time. Without `APP_PASSWORD` it has no login and listens only on this Mac; set the password before exposing it to a network.
- Camera passwords are hidden from the browser but stored as plain text in the local database.
- Bags fully hidden from the camera cannot be counted.
- Sample clips in `videos/samples` come from mixkit.co (Mixkit licence) and contain no sack loading.
