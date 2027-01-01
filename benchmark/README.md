# Benchmark day: record, label, train, deploy, test

Run everything on the Mac, in the project folder, unless a step says otherwise.
Before recording, aim the camera so the whole goal line is in view.
The lab PC and the Jetson must be on and reachable. Their logins are in `benchmark/hosts.sh` (copy `hosts.example.sh` once).

## 1. Record (on the Jetson's desktop)

Make two separate recordings. The test recording should use another time, light or ball, and is never trained on.
Press `c` to capture and `q` to quit. Pause at least 4 seconds between different kicks or positions.

    python3 ~/capture_dataset.py --out ~/dataset/day2_train
    python3 ~/capture_dataset.py --out ~/dataset/day2_test

Include: ball in front of, on and behind the line; near both posts; fast shots; ball partly hidden by feet, hands or robots;
several ball designs; bright, dim and shadowed light; and pictures with no ball but with shoes, caps, hands and robots.

## 2. Copy to the Mac

    bash -c '. benchmark/common.sh; rsync -a -e "$SSH_JETSON" $JETSON:dataset/day2_train $JETSON:dataset/day2_test dataset/'

## 3. Label

The improved model makes the first labels. Do this for `day2_train` and again for `day2_test`:

    .venv/bin/python dataset-tools/make_preannotations.py --model runs/detect/ball_v2_yolo26s/weights/best.pt --images dataset/day2_train --doc-root . --out labels/preannotations_day2_train.json

Import each JSON file into its own Label Studio project and correct **every** image, above all in the test recording.
Submit images without a ball too, with no box. Export as "YOLO with Images" and unzip to `labels/export_day2_train` and `labels/export_day2_test`.

## 4. Send to the lab PC

    bash benchmark/1_send_dataset.sh day2 --train labels/export_day2_train labels/export_ls --test labels/export_day2_test

`labels/export_ls` adds the 135 images labeled earlier. Leave it out to train only on the new recording.

## 5. Train and convert all models

    bash benchmark/2_train.sh

Progress opens in a terminal on the lab PC's desktop. When it shows `BENCHMARK_PC_FINISHED`, every model is trained,
converted to ONNX and scored on the test recording. If it stops halfway, run the same command again: finished models are skipped.
For the paper, train three times with different seeds: `bash benchmark/2_train.sh --seeds 0 1 2`.

## 6. Deploy to the Jetson and test

    bash benchmark/3_jetson.sh

Builds a TensorRT FP16 engine for each model on the Jetson, times it and prints the final table.
The six builds took 50 minutes in the trial. The Jetson continues alone if the Mac disconnects.
If the connection drops, run the same command again. Add `--precision fp16 fp32` to compare both.
The table is saved in `benchmark/transfer/day2/summary.csv`.

Every model on the live camera, one at a time (the pictures are copied to `benchmark/transfer/day2/results/`):

    bash benchmark/3_jetson.sh --live

## What is compared

* Models and settings are in `models.json`. All use 512x288 input, the same images, the same split and the same number of epochs.
* Starting weights are COCO for all models except SSD-MobileNetV2, which starts from an ImageNet backbone.
* Each trainer keeps its own standard online augmentation and optimizer. The light, colour, shadow and blur copies are the same for all.
* Speed covers resize, network and box decoding of a 1280x720 frame. It does not cover the camera or JPEG decoding.
* YOLO26 uses its NMS-free head; the others use the same NMS.
* Power is not measured: the Jetson Nano 2GB has no power sensor, so that needs a USB power meter.
* The modified YOLOv5 has a prepared entry `yolov5gl`. Put its config in the lab PC's `repos/yolov5/models/yolov5gl.yaml` and set `enabled` to true.

## Before training on the lab PC
On 2026-12-27 the PC restarted by itself three times when NanoDet training started, also with only a 180 W limit.
With these two limits all remaining training finished. They reset after every restart, so run them first:

    sudo nvidia-smi -pl 160
    sudo nvidia-smi -lgc 300,1200

The cause is not proven. Check the power supply and the graphics card's power cables.

## One long recording: pick distinct photos, split and auto-label them
From the project folder:

    .venv/bin/python benchmark/prepare_recording.py --images dataset/day2_train --name day2 --line 320 420

This keeps the originals, drops near-identical photos, puts whole capture moments into train or test, and writes
`preannotations_day2_train.json` and `preannotations_day2_test.json` in `labels/`. `--line` is the top and bottom of the goal line in
pixels: the auto-label model marked its right end as a ball, and those flat boxes are dropped.
In Label Studio, each project needs its own Local files storage for its photo folder. Add it, but do not press Sync.

## Compare two training rounds on the same test set

On the lab PC, in `~/goal-detector-training/benchmark`:

```bash
../.venv/bin/python compare.py --data day2 --exports photos369 day2
```

It prints the accuracy of every model with its 95% range. If the ranges overlap a lot, the test set cannot rank those models.

## Live speed: where the time goes, and 30 FPS

On the Jetson, in `~/goal-benchmark`, with no other program using the camera:

```bash
python3 live_fps.py --model yolov5n_s0 --modes now parallel half yuyv
```

It prints the FPS, the time of each step and the delay from exposure to result. `camera_check.py` measures the camera's rate per pixel format and exposure setting. Both put the camera settings back.
