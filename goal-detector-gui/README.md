# Goal Detector window

A window on the Jetson's desktop (screen or VNC) for goal-detector v0.0.2: start, stop, live view, goals and goal area.
Open it with the **Goal Detector** icon on the desktop, or `python3 ~/goal-detector-gui/gui.py`.

- **When the Jetson turns on**, the desktop opens without a login, this window opens and the detector and the sender
  start by themselves, with the saved goal area. This is done by `autostart.desktop`, copied to
  `~/.config/autostart/goal-detector.desktop`; delete that copy to turn it off.
- **Start** runs the detector and the program that sends goals to the GameController. **Stop** ends both.
- Closing the window doesn't stop them. When it is opened again it shows what is running.
- **Set goal area** shows the live camera picture without drawings (made brighter on the screen when the lab is dark).
  It takes 3 clicks: both ends of the goal line, then anywhere inside the goal. The area is then drawn over that whole
  side of the picture. *Find goal line* does all 3 by itself. Check that the yellow line is on the edge of the white
  line inside the goal, drag points if needed, then *Save goal area*. Needed again whenever the camera moves.
  The old area is kept in the detector's `config/calibration-DATE.json`; *Load previous area* shows the area in use,
  and when pressed again the one before.

- The big number is the goals that the **GameController counted** since the start. The small one below is the goals it
  didn't count (the game wasn't in Playing, no connection, ...).
- **Goal history** lists all goals with the reason and the photo. The same list is in the detector's `data/goals.csv`.

The detector (`~/goal-detector-v0.0.2`) got one addition for this: `/frame.jpg` in `web.py`, the camera picture without
drawings. The sender (`~/goal-link`) writes
the GameController's answer next to the data of each goal (`data/events/.goals`).
`config.json` holds their folders and the address of the GameController PC.
The live view is only made while the window is visible.

Tests without a window: `python3 -m unittest test_gui`. Logs: `logs/` in the detector's and the sender's folder.
