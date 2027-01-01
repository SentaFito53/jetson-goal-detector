#!/usr/bin/env python3
"""Window for the goal detector on the Jetson: start, stop, live view and goal area.

    python3 gui.py [--start] [--config config.json]

Needs only what the Jetson already has: Python 3.6, tkinter and Pillow.
"""

import argparse
import fcntl
import io
import json
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox

from PIL import Image, ImageTk

import control
import history
import zone

W, H = 960, 540          # live view; the camera picture is 640x360
VIEW_FPS = 8             # enough to look at, and light for the Jetson
BLUE, YELLOW, GREEN, RED = "#2563EB", "#FACC15", "#16A34A", "#DC2626"
BG, PANEL, TEXT, MUTED, LINE = "#F3F4F6", "#FFFFFF", "#111827", "#6B7280", "#E5E7EB"
FONT = "Ubuntu"
NEXT = zone.hint([(0, 0), (1, 0)])  # "Now click once inside the goal."
STATES = {
    "READY": ("Watching for goals", GREEN),
    "CONFIRMING": ("Ball in the goal area...", YELLOW),
    "LOCKED": ("Ball lies in the goal area", BLUE),
    "NO_ZONE": ("Goal area is not set", RED),
    "IDLE": ("Goals are not counted: press Start", MUTED),
}


class Button(tk.Label):
    """A flat button that looks the same everywhere (the desktop's theme makes tk buttons grey)."""

    def __init__(self, parent, text, command, color=BLUE, fg="white", size=13):
        super().__init__(parent, text=text, bg=color, fg=fg, font=(FONT, size, "bold"), pady=10, cursor="hand2")
        self.color, self.fg, self.command, self.enabled = color, fg, command, True
        self.bind("<ButtonRelease-1>", self._click)

    def _click(self, event):
        if self.enabled and 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height():
            self.command()

    def enable(self, on):
        if on != self.enabled:
            self.enabled = on
            self.config(bg=self.color if on else LINE, fg=self.fg if on else "#9CA3AF",
                        cursor="hand2" if on else "arrow")


def brighten(img):
    """Makes a dark camera picture easy to see. Only for the screen: the detector gets the real picture."""
    hist, seen, top = img.convert("L").histogram(), 0, 255
    total = sum(hist)
    for top in range(255, 0, -1):
        seen += hist[top]
        if seen > total * 0.01:
            break
    mean = sum(i * n for i, n in enumerate(hist)) / float(total)
    if mean >= 60:
        return img, False
    return img.point([int(255 * min(1.0, i / float(max(top, 30))) ** 0.6) for i in range(256)] * 3), True


class App(object):
    def __init__(self, root, ctl):
        self.root, self.ctl = root, ctl
        self.status = self.link = self.jpeg = self.photo = None
        self.running = False
        self.busy = ""            # text while starting or stopping
        self.started = 0.0
        self.visible = True
        self.calibrating = False
        self.points, self.drag = [], None  # two points on the goal line and one in the goal
        self.custom = []          # an earlier area that isn't one side of a straight line
        self.cursor = None
        self.history = None       # the window with all goals
        self.seen_result = None   # the newest goal that was shown over the picture
        self.flash_until = 0.0
        self.old = []             # the goal area in use
        self.raw = None           # newest camera picture without drawing, as JPEG
        self.note = ""            # result of the automatic search
        self.asked_zone = False
        self.closing = False
        self.results = []         # functions that threads want to run in the window's thread
        self._build()
        threading.Thread(target=self._poll_loop, daemon=True).start()
        threading.Thread(target=self._stream_loop, daemon=True).start()
        self._tick()

    # ------------------------------------------------------------------ window
    def _build(self):
        r = self.root
        r.title("Goal Detector")
        r.configure(bg=BG)
        r.resizable(False, False)
        r.geometry("+%d+%d" % (max(0, (r.winfo_screenwidth() - W - 326) // 2), max(0, (r.winfo_screenheight() - H - 120) // 2)))
        top = tk.Frame(r, bg=BLUE)
        top.pack(fill="x")
        self.title = tk.Label(top, text="Goal Detector", bg=BLUE, fg="white", font=(FONT, 16, "bold"), pady=8, padx=14)
        self.title.pack(side="left")
        self.pill = tk.Label(top, text="", bg=BLUE, fg="white", font=(FONT, 13, "bold"), padx=14)
        self.pill.pack(side="right")

        body = tk.Frame(r, bg=BG)
        body.pack(padx=12, pady=12)
        self.view = tk.Canvas(body, width=W, height=H, bg="#1F2937", highlightthickness=0)
        self.view.pack(side="left")
        self.picture = self.view.create_image(0, 0, anchor="nw")
        self.message = self.view.create_text(W // 2, H // 2, fill="white", font=(FONT, 18), justify="center", width=W - 80)
        self.tag = self.view.create_text(12, 10, anchor="nw", fill="white", font=(FONT, 12, "bold"))
        self.flash_back = self.view.create_rectangle(0, 0, 0, 0, outline="", state="hidden")
        self.flash = self.view.create_text(W // 2, 60, font=(FONT, 26, "bold"), fill="white", justify="center", width=W - 60)
        self.view.bind("<Button-1>", self._press)
        self.view.bind("<Motion>", self._hover)
        self.view.bind("<B1-Motion>", self._move)
        self.view.bind("<ButtonRelease-1>", lambda e: setattr(self, "drag", None))
        self.view.bind("<Button-3>", lambda e: self.undo())

        side = tk.Frame(body, bg=PANEL, width=290, height=H)
        side.pack(side="left", padx=(12, 0))
        side.pack_propagate(False)
        self.run_panel = self._run_panel(side)
        self.cal_panel = self._cal_panel(side)
        self.run_panel.pack(fill="both", expand=True, padx=14, pady=12)

        r.bind("<Map>", lambda e: setattr(self, "visible", True))
        r.bind("<Unmap>", lambda e: setattr(self, "visible", False))
        r.bind("<Escape>", lambda e: self.calibrating and self.cancel())
        r.bind("<Return>", lambda e: self.calibrating and self.save_button.enabled and self.save())
        r.protocol("WM_DELETE_WINDOW", self.close)

    def _run_panel(self, parent):
        p = tk.Frame(parent, bg=PANEL)
        self.start_button = Button(p, "Start", self.start, GREEN, size=16)
        self.start_button.pack(fill="x")
        self.stop_button = Button(p, "Stop", self.stop, RED)
        self.stop_button.pack(fill="x", pady=(8, 0))
        self.cal_button = Button(p, "Set goal area", self.calibrate, BLUE)
        self.cal_button.pack(fill="x", pady=(8, 10))
        tk.Label(p, text="GOALS RECORDED BY GAMECONTROLLER", bg=PANEL, fg=MUTED, font=(FONT, 9, "bold")).pack(anchor="w")
        self.goals = tk.Label(p, text="-", bg=PANEL, fg=TEXT, font=(FONT, 40, "bold"))
        self.goals.pack(anchor="w")
        self.unrecorded = tk.Label(p, text="", bg=PANEL, fg=MUTED, font=(FONT, 11, "bold"))
        self.unrecorded.pack(anchor="w")
        Button(p, "Goal history", self.show_history, LINE, TEXT, 11).pack(fill="x", pady=(6, 6))
        self.rows = {}
        for name in ("Last goal", "Ball", "Speed", "Camera", "Goal area", "GameController", "Memory", "Temperature"):
            row = tk.Frame(p, bg=PANEL)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=name, bg=PANEL, fg=MUTED, font=(FONT, 11)).pack(side="left")
            self.rows[name] = tk.Label(row, text="-", bg=PANEL, fg=TEXT, font=(FONT, 11, "bold"))
            self.rows[name].pack(side="right")
        return p

    def _cal_panel(self, parent):
        p = tk.Frame(parent, bg=PANEL)
        tk.Label(p, text="Set goal area", bg=PANEL, fg=TEXT, font=(FONT, 16, "bold")).pack(anchor="w")
        tk.Label(p, bg=PANEL, fg=TEXT, font=(FONT, 11), justify="left", wraplength=260, text=(
            "3 clicks:\n1 and 2: both ends of the goal line\n3: anywhere inside the goal\n\n"
            "Put the line on the edge of the white line that is inside the goal. "
            "Drag a point to move it. Find goal line does all 3 for you.\n\n"
            "Blue dashes: the area in use now.")).pack(anchor="w", pady=(6, 8))
        self.find_button = Button(p, "Find goal line", self.find_line, BLUE)
        self.find_button.pack(fill="x", pady=(0, 8))
        self.hint = tk.Label(p, bg=PANEL, fg=RED, font=(FONT, 11, "bold"), justify="left", wraplength=260,
                             height=3, anchor="nw")
        self.hint.pack(fill="x")
        self.save_button = Button(p, "Save goal area", self.save, GREEN)
        self.save_button.pack(fill="x")
        row = tk.Frame(p, bg=PANEL)
        row.pack(fill="x", pady=6)
        self.undo_button = Button(row, "Undo", self.undo, LINE, TEXT, 11)
        self.undo_button.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.clear_button = Button(row, "Clear", self.clear, LINE, TEXT, 11)
        self.clear_button.pack(side="left", fill="x", expand=True, padx=(4, 0))
        self.old_button = Button(p, "Load previous area", self.load_previous, LINE, TEXT, 11)
        self.old_button.pack(fill="x")
        Button(p, "Cancel", self.cancel, LINE, TEXT, 11).pack(fill="x", pady=(6, 0))
        return p

    # ------------------------------------------------------------------ threads
    def _poll_loop(self):
        while not self.closing:
            running = bool(self.ctl.detector_pids())
            status = self.ctl.status() if running else None
            link = self.ctl.link_state()
            self.running, self.status, self.link = running, status, link
            time.sleep(1.0)

    def _stream_loop(self):
        while not self.closing:
            if self.status is None or not self.visible:
                self.jpeg = None
                time.sleep(0.3)
                continue
            try:
                if self.calibrating:
                    try:
                        self.raw = self.jpeg = self.ctl.picture()
                    except RuntimeError as e:
                        self.raw, self.note = None, str(e)
                    time.sleep(0.2)
                    continue
                for data in self.ctl.stream():
                    if self.closing or not self.visible or not self.running or self.calibrating:
                        break
                    self.jpeg = data
            except (OSError, ValueError):
                pass
            time.sleep(0.3)

    def _in_background(self, text, work, done=None):
        """Run work() without freezing the window."""
        self.busy = text

        def run():
            error = None
            try:
                work()
            except Exception as e:  # shown to the person
                error = str(e)

            def finish():
                self.busy = ""
                if error:
                    messagebox.showerror("Goal Detector", error, parent=self.root)
                elif done:
                    done()
            self.results.append(finish)
        threading.Thread(target=run, daemon=True).start()

    # ------------------------------------------------------------------ drawing
    def _tick(self):
        while self.results:
            self.results.pop(0)()
        data, self.jpeg = self.jpeg, None
        if data and self.running:
            try:
                img = Image.open(io.BytesIO(data)).convert("RGB")
                dark = False
                if data is self.raw:
                    img, dark = brighten(img)
                img = img.resize((W, H), Image.BICUBIC if self.calibrating else Image.BILINEAR)
                self.view.itemconfig(self.tag, text="LIVE CAMERA  %s%s" % (
                    time.strftime("%H:%M:%S"), "  (dark, shown brighter)" if dark else "") if self.calibrating else "")
                if self.photo is None:
                    self.photo = ImageTk.PhotoImage(img)
                else:
                    self.photo.paste(img)
                self.view.itemconfig(self.picture, image=self.photo)
            except (OSError, ValueError):
                pass  # one broken picture
        self._show_status()
        self.root.after(1000 // VIEW_FPS, self._tick)

    def _show_status(self):
        s, running = self.status, self.running
        ready = running and s is not None and s["detector"]["fps"] > 0
        if ready and time.time() - self.started > 2:
            self.started = 0
        starting = running and not ready or self.started and time.time() - self.started < 5
        if not running or self.photo is None or not ready:
            text = self.busy or ("Starting. Loading the ball model takes 10 to 30 seconds..." if starting else
                                 "The goal detector is stopped.\nPress Start." if not running else "")
            if s and not s["camera"]["connected"]:
                text = "The camera is not connected."
            self.view.itemconfig(self.message, text=text)
            if not running:
                self.view.itemconfig(self.picture, image="")
                self.photo = None
        else:
            self.view.itemconfig(self.message, text="")

        if self.busy:
            pill, color = self.busy, YELLOW
        elif not running:
            pill, color = ("Starting...", YELLOW) if starting else ("Stopped", "white")
        elif not ready:
            pill, color = "Starting...", YELLOW
        else:
            pill, color = STATES.get(s["state"], (s["state"], "white"))
            color = YELLOW if s["state"] in ("NO_ZONE", "IDLE") else "white"
        self.pill.config(text=pill, fg=color)
        self.title.config(text="Goal Detector %s" % (s["device_name"] if s else ""))

        idle = not self.busy and not starting
        off = bool(ready and not s["armed"])  # switched off on the detector's web page
        self.start_button.enable(idle and (not running or off))
        self.stop_button.enable(not self.busy and running)
        self.cal_button.enable(bool(not self.busy and ready))
        if self.calibrating:
            if not running:
                self.cancel()
            return
        if ready and not s["calibrated"] and not self.asked_zone:
            self.asked_zone = True
            self.calibrate()
            return
        self._rows(s if ready else None)

    def _rows(self, s):
        def put(name, text, color=TEXT):
            self.rows[name].config(text=text, fg=color)
        link = {"connected": ("connected", GREEN), "no connection": ("no connection", RED), "off": ("off", MUTED),
                "connecting": ("connecting", MUTED)}.get(self.link, ((self.link or "-")[:22], RED))
        put("GameController", *link)
        if s is None:
            self.goals.config(text="-")
            self.unrecorded.config(text="")
            for name in self.rows:
                if name != "GameController":
                    put(name, "-")
            return
        if "recorded" in s:
            self.goals.config(text=str(s["recorded"]))
            self.unrecorded.config(text="Not recorded: %d%s" % (
                s["unrecorded"], "   waiting: %d" % s["waiting"] if s["waiting"] else ""), fg=MUTED)
            self._flash(s["last_result"])
        else:  # the detector was started before the update
            self.goals.config(text="-")
            self.unrecorded.config(text="Press Stop, then Start to update.", fg=RED)
        d, mem, temps = s["detector"], s["system"].get("mem") or {}, s["system"].get("temps") or {}
        put("Last goal", s["last_goal"] or "none")
        others = "  +%d other" % s["others"] if s.get("others") else ""
        put("Ball", ("seen (%d%%)" % (s["ball"]["conf"] * 100) if s["ball"] else "not in view") + others)
        put("Speed", "%.0f pictures/s" % d["fps"], TEXT if d["fps"] >= 20 else RED)
        put("Camera", "%.0f fps" % s["camera"]["fps"] if s["camera"]["connected"] else "not connected",
            TEXT if s["camera"]["connected"] else RED)
        put("Goal area", "set" if s["calibrated"] else "not set",
            TEXT if s["calibrated"] else RED)
        put("Memory", "%d of %d MB" % (mem.get("used_mb", 0), mem.get("total_mb", 0)) if mem else "-")
        put("Temperature", "%d °C" % max(temps.values()) if temps else "-")

    def _draw_zone(self):
        v = self.view
        v.delete("zone")
        if not self.calibrating:
            return

        def px(points):
            return [c for x, y in points for c in (x * W, y * H)]
        if len(self.old) >= 3:
            v.create_line(px(self.old + self.old[:1]), fill="#60A5FA", width=2, dash=(8, 6), tags="zone")
        pts, text = self.points, zone.hint(self.points)
        if self.custom:
            pts, text = [], zone.problem(self.custom)
        new = self.area()
        if not new and len(pts) == 2 and self.cursor and not zone.hint(pts + [self.cursor]):
            new = zone.half(pts[0], pts[1], self.cursor)  # shows the side while the mouse moves
        if new:
            v.create_polygon(px(new), fill=YELLOW, stipple="gray12", outline="", tags="zone")
            v.create_line(px(new + new[:1]), fill=YELLOW, width=2, tags="zone")
        elif len(pts) >= 2:
            v.create_line(px(pts[:2]), fill=YELLOW, width=2, tags="zone")
        for i, (x, y) in enumerate(pts):
            x, y = x * W, y * H
            # hollow, so that the edge of the line stays visible under the point
            v.create_oval(x - 9, y - 9, x + 9, y + 9, outline=YELLOW, width=3, tags="zone")
            v.create_text(min(max(x + 18, 10), W - 20), min(max(y + 18, 10), H - 20),
                          text="GOAL" if i == 2 else str(i + 1), font=(FONT, 13, "bold"), fill=YELLOW, tags="zone")
        self.hint.config(text=self.note or text or "Ready to save.", fg=RED if text and len(pts) >= 2 and text != NEXT
                         else TEXT if text else GREEN)
        self.save_button.enable(not text)
        self.undo_button.enable(bool(self.points or self.custom))
        self.clear_button.enable(bool(self.points or self.custom))

    def area(self):
        """The goal area that would be saved now, or []."""
        if self.custom:
            return self.custom
        return zone.half(*self.points) if len(self.points) == 3 and not zone.hint(self.points) else []

    # ------------------------------------------------------------------ goal area
    def calibrate(self):
        self.points, self.custom, self.old, self.raw = [], [], self.ctl.zone(), None
        self.note, self.cursor = "", None
        self.calibrating = True
        self.run_panel.pack_forget()
        self.cal_panel.pack(fill="both", expand=True, padx=14, pady=12)
        self.old_button.enable(bool(self.ctl.zone() or self.ctl.backup_file()))
        self.view.config(cursor="crosshair")
        self._draw_zone()

    def cancel(self):
        self.calibrating, self.raw = False, None
        self.view.itemconfig(self.tag, text="")
        self.cal_panel.pack_forget()
        self.run_panel.pack(fill="both", expand=True, padx=14, pady=12)
        self.view.config(cursor="")
        self._draw_zone()

    def _press(self, event):
        if not self.calibrating:
            return
        x, y = zone.clamp(event.x / float(W), event.y / float(H))
        self.note, self.custom = "", []
        self.drag = zone.nearest(self.points, x, y, 16.0 / W, 16.0 / H)
        if self.drag is None:
            self.points = self.points[:2] + [(x, y)]  # a click with 3 points changes the side of the goal
            self.drag = len(self.points) - 1
        self._draw_zone()

    def _move(self, event):
        if self.calibrating and self.drag is not None and self.drag < len(self.points):
            self.points[self.drag] = zone.clamp(event.x / float(W), event.y / float(H))
            self._draw_zone()

    def _hover(self, event):
        if self.calibrating and len(self.points) == 2:
            self.cursor = zone.clamp(event.x / float(W), event.y / float(H))
            self._draw_zone()

    def undo(self):
        if self.calibrating and (self.points or self.custom):
            self.note, self.custom = "", []
            self.points = self.points[:-1]
            self._draw_zone()

    def find_line(self):
        """Suggests the area from the white line in the picture. The person checks it before saving."""
        data = self.raw
        if not data:
            return
        self.find_button.enable(False)
        self.hint.config(text="Looking for the line...", fg=MUTED)

        def work():
            points, note = [], ""
            try:
                import cv2              # only loaded when needed, to save memory
                import numpy as np
                import findline
                try:
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    points = zone.three_points(findline.find(img, self.old))
                    note = "Line found. Check it, then save. Wrong side? Click inside the goal."
                except findline.NotFound as e:
                    note = str(e)
            except Exception as e:  # shown to the person
                note = "The search failed: %s" % e

            def finish():
                self.find_button.enable(True)
                if self.calibrating:
                    self.note = note
                    if points:
                        self.points, self.custom = points, []
                    self._draw_zone()
            self.results.append(finish)
        threading.Thread(target=work, daemon=True).start()

    def clear(self):
        self.points, self.custom, self.note = [], [], ""
        self._draw_zone()

    def load_previous(self):
        """First the area in use, to change it; pressed again, the one before."""
        now, points, shown = self.ctl.zone(), [], self.area()
        backup = self.ctl.backup_file()
        if backup:
            with open(backup) as f:
                points = [tuple(p) for p in json.load(f)["points"]]
        same = len(shown) == len(now) and all(abs(a - b) < 0.001 for p, q in zip(shown, now) for a, b in zip(p, q))
        area = list(points if points and (same or not now) else now)
        self.note, self.points = "", zone.three_points(area)
        self.custom = [] if self.points else area
        self._draw_zone()

    def save(self):
        points = self.area()

        def done():
            self.cancel()
        self._in_background("Saving...", lambda: self.ctl.save_zone(points), done)

    # ------------------------------------------------------------------ goals
    def _flash(self, result):
        """Shows the newest goal over the picture for some seconds."""
        if result and self.seen_result is not None and result["id"] != self.seen_result:
            self.view.itemconfig(self.flash, text="GOAL! Recorded." if result["recorded"] else "Goal not recorded\n" + history.short(result["reason"]))
            x1, y1, x2, y2 = self.view.bbox(self.flash)
            self.view.coords(self.flash_back, x1 - 20, y1 - 10, x2 + 20, y2 + 10)
            self.view.itemconfig(self.flash_back, fill=GREEN if result["recorded"] else "#C2410C", state="normal")
            self.view.tag_raise(self.flash_back)
            self.view.tag_raise(self.flash)
            self.flash_until = time.time() + 4
        self.seen_result = result["id"] if result else 0
        if self.flash_until and time.time() > self.flash_until:
            self.flash_until = 0.0
            self.view.itemconfig(self.flash, text="")
            self.view.itemconfig(self.flash_back, state="hidden")

    def show_history(self):
        if self.history is not None and self.history.winfo_exists():
            self.history.deiconify()
            self.history.lift()
        else:
            self.history = history.History(self.root, self.ctl)

    # ------------------------------------------------------------------ start and stop
    def start(self):
        self.started = time.time()
        self.asked_zone = False
        off = self.running and self.status and not self.status["armed"]
        self._in_background("Starting...", self.ctl.monitor if off else self.ctl.start)

    def stop(self):
        if messagebox.askyesno("Goal Detector", "Stop the goal detector?\nNo goals are counted until you press Start.",
                               parent=self.root, icon="warning", default="no"):
            self._in_background("Stopping...", self.ctl.stop)

    def close(self):
        """The detector goes on without the window."""
        self.closing = True
        self.root.destroy()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(here, "config.json"))
    ap.add_argument("--start", action="store_true", help="also start the detector (used when the Jetson turns on)")
    args = ap.parse_args()
    root = tk.Tk(className="goal-detector")
    try:
        root.iconphoto(True, tk.PhotoImage(file=os.path.join(here, "icon.png"), master=root))
    except tk.TclError:
        pass  # the window works without its icon
    lock = open(args.config + ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        root.withdraw()
        messagebox.showinfo("Goal Detector", "The window is already open.")
        sys.exit(0)
    app = App(root, control.Control(control.load(args.config)))
    if args.start:
        app.start()
    root.mainloop()


if __name__ == "__main__":
    main()
