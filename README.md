# Face verification with liveness detection

The face module of an attendance kiosk: it finds a face, checks that it is live and not a print, mask or screen, and then identifies the person or reports that they are unknown.

![The kiosk pipeline](docs/architecture.png)

## Results

| | Target | Result | |
|---|---|---|---|
| A1 LFW accuracy | at least 99.0% | 99.85% | Met |
| A1 LFW TAR at FAR 1% | at least 97% | 99.83% | Met |
| A2 LFW open-set identification at 1% false alarms | at least 90% | 99.54% | Met |
| A3 CelebA-Spoof APCER / BPCER | at most 5% each | 12.9% / 1.2% | **Not met** |
| A4 LCC-FASD ACER, never trained or tuned on | at most 30% | 17.0% | Met |
| A5 Largest attribute gap | explain above 3 points | 0.2 points | Met |
| A6 Full pipeline at 640x480 on the CPU | at least 10 FPS | 23 FPS (Apple M4) | Met |

A3 is missed mainly because of faces shown on a computer screen. The chart splits the accepted spoofs by picture format, which explains most of the errors.

![Accepted spoofs by attack type and picture format](results/pad_formats.png)

## Run the kiosk

```bash
.venv/bin/streamlit run app.py
```

Then open http://localhost:8501. The camera stays off until you choose it.

## Set up on another computer

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Three pretrained models go in `models/`:

- `face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx` from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo)
- `w600k_r50.onnx` from InsightFace's [buffalo_l pack](https://github.com/deepinsight/insightface/releases/tag/v0.7), renamed `arcface_w600k_r50.onnx` (non-commercial research only)

## Reproduce the results

| Step | Command (each starts with `.venv/bin/python -m`) |
|---|---|
| LFW: A1, A2, A5 and the alignment test | `src.lfw` |
| Fetch the CelebA-Spoof subset | `src.fetch_celeba_spoof train,test`, `src.find_formats`, `src.fetch_celeba_spoof rare` |
| Fetch the LCC-FASD test split | `src.fetch_lcc_fasd` |
| Haar against YuNet | `src.detect_bench lfw` and `src.detect_bench spoof` |
| Train the liveness cues and their fusion | `src.train_pad classic`, `src.train_pad cnn cnn`, `src.train_pad cnn wide`, `src.train_pad fusion` |
| A3 and A4 | `src.eval_pad` |
| Error analysis and cue comparison | `src.errors` and `src.validation` |
| A6 | `src.speed` |
| Viva rehearsal | `src.rehearse_viva` |
| Kiosk rule and privacy checks | `src.test_kiosk` |
| Figures, diagrams (needs draw.io) and this README | `src.figures`, `src.diagrams`, `src.make_readme` |

LFW needs `lfw.tgz`, `pairs.txt` and `lfw_attributes.txt` in `data/lfw/`. CelebA-Spoof needs the authors' two intra-test label files and the archive index in `data/celeba_spoof/`.

## Privacy and licences

- `data/` holds faces and is ignored by Git. Never publish it. CelebA-Spoof and the ArcFace model are for non-commercial research only, so use the liveness models trained here (`models/pad_*`) for that purpose only.
- The kiosk stores encrypted embeddings and a log of IDs, times and scores. It never stores pictures.
- "Delete this person's data" and "Erase everything" are in the Records and privacy tab.
