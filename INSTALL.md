# Installation

Needed: a Jetson Nano 2GB with JetPack 4.6 (Ubuntu 18.04, Python 3.6, TensorRT 8.2), at least 3 GB of swap, a USB webcam on
the crossbar that sees the whole goal line, and a PC with the GameController (optional). Commands are for the user `nano`.

## 1. Copy the folders to the Jetson

On your computer, in this folder (`JETSON_IP` is the address of the Jetson):

    scp -r goal-detector-v0.0.2 goal-detector-gui nano@JETSON_IP:
    ssh nano@JETSON_IP mkdir -p goal-link
    scp gamecontroller-goal/jetson/goal_link.py nano@JETSON_IP:goal-link/

## 2. Detector

On the Jetson:

    cd ~/goal-detector-v0.0.2
    ./install.sh

This checks the system and the camera and builds the TensorRT engine from `models/yolov5n_s0.onnx`. That takes 10 to 25
minutes. The engine only works on the device it was built on. Then run `./run.sh` and open `http://JETSON_IP:8080` in a
browser. Stop it with Ctrl+C. Use this web page only on a network you trust, because it has no password.

## 3. Window on the desktop

    sudo apt install python3-tk python3-pil.imagetk
    cd ~/goal-detector-gui
    cp -n config.example.json config.json
    cp goal-detector.desktop ~/Desktop/

Put the address of the GameController PC into `config.json`, or set `send_goals` to `false` to use the detector alone.
For another user than `nano`, change the paths in the two `.desktop` files. To start everything together with the desktop:

    mkdir -p ~/.config/autostart
    cp autostart.desktop ~/.config/autostart/goal-detector.desktop

## 4. Set the goal area

Open **Goal Detector**, press Start, then **Set goal area** and **Find goal line** (or click both ends
of the line and a point inside the goal). Check that the yellow line is on the edge of
the white line inside the goal, then save. Do this again whenever the camera moves.

## 5. GameController

Each device needs its own name and key. Make the key on the Jetson:

    python3 ~/goal-link/goal_link.py keygen GD-01

Then follow [gamecontroller-goal/README.md](gamecontroller-goal/README.md) from section 1. It also explains the network and the tests.
**Never publish a `.key` file: anyone who has it can add goals.**

## Check without a Jetson

    cd goal-detector-v0.0.2 && python3 tests/test_core.py
    cd ../goal-detector-gui && python3 -m unittest test_gui
    cd ../gamecontroller-goal/jetson && python3 -m unittest test_goal_link
