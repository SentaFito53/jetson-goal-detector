# Goal detector for RoboCup humanoid soccer

A small device on the crossbar of a goal that sees when the ball is in the goal and reports it to the
GameController. It runs on an NVIDIA Jetson Nano 2GB with a Logitech USB webcam (C920 or similar). Bachelor final project.

    webcam -> YOLOv5n ball detector (TensorRT) -> goal decision -> GameController

![The window on the Jetson](goal-detector-gui/screenshots/auto_goal_line.png)

To install it, see [INSTALL.md](INSTALL.md).

## Folders

| Folder | What it is |
|---|---|
| `goal-detector-v0.0.2/` | The detector for the Jetson: camera, ball model, goal decision, web page (README in Indonesian) |
| `goal-detector-gui/` | The window on the Jetson's desktop: start, stop, live view, goal area |
| `gamecontroller-goal/` | The sender from the Jetson to the GameController, and how to use both |
| `benchmark/` | Training and comparing six ball models, with the result tables in `benchmark/transfer/` |
| `dataset-tools/` | Scripts that prepare the labeled photos for training |

The photos, labels and training runs are not in the public repository. The GameController with the goal detector input
is a changed copy of the
[official HSL GameController](https://github.com/RoboCup-HumanoidSoccerLeague/GameController) and is kept separately.

## Results so far

Six models were trained for 100 epochs and tested on 113 photos with 181 balls, on the Jetson with TensorRT FP16:

| Model | mAP50-95 | Missed balls | False boxes | Live fps | Delay (ms) |
|---|---|---|---|---|---|
| **YOLOv5n (used)** | 0.898 | 1 | 1 | 30.0 | 50 |
| YOLO26n | 0.889 | 2 | 3 | 30.0 | 56 |
| YOLO11n | 0.894 | 2 | 3 | 30.0 | 58 |
| YOLOv8n | 0.886 | 1 | 1 | 29.9 | 57 |
| NanoDet-Plus-m | 0.895 | 0 | 1 | 27.9 | 85 |
| SSD-MobileNetV2 | 0.891 | 9 | 2 | 25.3 | 88 |

Source: `benchmark/transfer/day2/ranked_models.csv`. The accuracies are too close to rank the models by accuracy.
YOLOv5n was chosen for its speed, delay and memory use.

## Known limits

- The test photos come from the same session and light as most of the training photos, so the accuracy in other places is unknown.
- The training photos have no shoes, feet or robots. Feet and hands are refused by their color,
  but a shoe with white parts can still count as a ball.
- The decision uses the ball's place in the camera picture, not its real position in 3D.
- Only the ball with the highest confidence can score. A second ball that is seen better hides the first one.
- The goal area must be set again whenever the camera moves.
- The final tests with measured shots are not done yet.
