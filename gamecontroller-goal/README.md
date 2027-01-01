# Goal detector to HSL GameController

- `hsl-gamecontroller/`: the official GameController of the RoboCup Humanoid Soccer League
  (commit b2955dd, 2026-11-28, just after 7.1.0-rc.1) with a goal detector input, on the local
  branch `goal-detector-link`. Without `--goal-detector-keys` the input is off.
- `jetson/goal_link.py`: the sender for the Jetson. It needs only Python 3.6. It reads the goals
  that the goal detector stores, so the detector itself is not changed.

**Status (2027-01-01):** in use on the GC PC (`~/goal-gamecontroller`, app menu entry "GameController (goal
detector)") and on the Jetson (`~/goal-link`, as GD-01, together with goal-detector-v0.0.2). Tested between the two
with a test video: goal counted at once for the right team. The versions before it, with one shared `goal.key`, are kept as
`~/goal-gamecontroller-old` and `~/goal-link-old`; they only work together. Not tested yet: a real ball with v0.0.2, the
Ethernet cable, real robots and two Jetsons.

`hsl-gamecontroller/` and `usb/` are not in the public repository. The GameController is built on GitHub in a separate private repository.

## 1. Names and keys

Every device on a goal has its own name (GD-01, GD-02) and its own key. The device doesn't know at which
goal it is mounted. The operator chooses left or right for its name in the GameController, so devices can
be swapped without changing anything on them.

- On the device, `~/goal-link/GD-01.key` contains its name and key. Make it once, on the device itself:
  `python3 ~/goal-link/goal_link.py keygen GD-01`
- On the GC PC, `GameController/goal-detectors.keys` contains the lines of all devices (at most 3).
  The GameController reads it when it starts.

Copy key files only with SSH or a USB stick. Don't send them by chat or put them on GitHub. **Anyone with a
key can add goals**, so for a match only the devices on the goals should have one. To lock a device out,
delete its line on the GC PC.

`usb/goal-link` on the Mac has the key of GD-02, so that the Mac can play the second device until there is
one. The second Jetson gets a new key with `keygen GD-02`, which replaces the line on the GC PC.

## 2. GC PC (Ubuntu)

1. Unpack `GameController-linux.tar.gz`, put `goal-detectors.keys` into the folder `GameController` and run:

       sh GameController/start.sh --competition middle_advanced --home-team 5 --away-team 42 --goal-detector-auto

   These two teams have colors that don't clash. Other teams can be chosen in the launcher. If
   Start is gray, change the colors with a red border.
   Without `--goal-detector-auto` every goal waits for the operator.
2. If no window opens, run `sudo apt install libxkbcommon-x11-0` and try again.
3. If `sudo ufw status` says active, run `sudo ufw allow 3750/tcp`.
4. In the launcher, choose the network interface of the robots' network, then press Start. The goal
   detector works on every interface.
5. The row at the top shows the last message and one button per device, for example `GD-01: left`.
   Click the button to change the side. The choice is remembered. Check it before every match:
   the wrong side gives the goal to the wrong team. `(offline)` means that nothing came from the device for
   10 seconds.

With `--goal-detector-auto`, Accept Goal and Dismiss appear only for a goal that comes while play is stopped
with Stop Play.

## 3. Network between the Jetson and the GC PC

- **Cable (recommended for the first test).** Connect the Jetson directly to the GC PC. The Jetson
  has 192.168.10.2. Give the GC PC's Ethernet port the address 192.168.10.1, netmask
  255.255.255.0, no gateway. `IP` below is then 192.168.10.1. The Mac uses the same address on
  this cable, so don't connect both to the Jetson through a switch.
- **Same router or Wi-Fi.** `IP` is the address of the GC PC there (`ip a`). Campus Wi-Fi often blocks traffic between devices. Then use the cable.

## 4. Jetson

1. Copy `goal_link.py` to `~/goal-link` on the Jetson and make its key (see 1).
2. Check the connection. The row in the GameController must show "connection test of GD-01 OK":
   `python3 ~/goal-link/goal_link.py --host IP test`
3. Bring the game to **Playing** (Ready, Set, Playing). Goals are refused in all other states.
4. Send one goal by hand: `python3 ~/goal-link/goal_link.py --host IP goal`
5. Send real detections. The goal detector must run with a calibrated goal zone. Its own "Send goals
   to GameController" must stay off, because it uses the old format without protection:
   `python3 ~/goal-link/goal_link.py --host IP watch ~/goal-detector-v0.0.2/data/events`

Left and right are the goals as the operator sees the field. The GameController works out the scoring team,
also after the teams switch sides.

## If it doesn't work

| Message on the Jetson | Check |
|---|---|
| `no connection ... timed out` | IP address, cable, firewall on the GC PC |
| `no connection ... refused` | the game must be started (not only the launcher), with `goal-detectors.keys` |
| `does it have the same key` | the line in `goal-detectors.keys` must be the same as in the device's `.key` file |
| `choose left or right for this device` | click the button of the device in the top row |
| `not in the Playing state` | bring the game to Playing |

## Protection

Each message is signed with the key of its device (HMAC-SHA256) over a random number that the
GameController sends first. Messages without the right key for their name, changed messages and recorded messages are
refused. The content is not encrypted. A goal that is sent again counts once, and goals older than
10 seconds are refused. The GameController listens on TCP port 3750.

Log files that contain goal detector messages can't be read by the official log tools, only by the
ones in this copy.
