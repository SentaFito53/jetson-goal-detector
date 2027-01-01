"""The window with all goals: recorded by the GameController or not, with the picture of each goal."""

import os
import re
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

GREEN, RED, TEXT, MUTED, PANEL = "#15803D", "#C2410C", "#111827", "#6B7280", "#FFFFFF"
FONT = "Ubuntu"
SHOWN = 1000  # newest goals in the list; the file has all


def short(reason):
    """The reason without the part that the list shows anyway."""
    reason = re.sub(r"^goal ignored: ", "", reason)
    return "no connection to the GameController" if reason.startswith("no connection to ") else reason


class History(tk.Toplevel):
    def __init__(self, parent, ctl):
        super().__init__(parent, bg=PANEL)
        self.ctl, self.stamp, self.rows, self.photo = ctl, None, {}, None
        self.title("Goal history")
        self.resizable(False, False)
        self.geometry("+%d+%d" % (max(0, (self.winfo_screenwidth() - 1216) // 2), 90))
        self.summary = tk.Label(self, bg=PANEL, fg=TEXT, font=(FONT, 13, "bold"), anchor="w")
        self.summary.pack(fill="x", padx=12, pady=(10, 6))
        body = tk.Frame(self, bg=PANEL)
        body.pack(padx=12)
        style = ttk.Style(self)
        style.configure("Goals.Treeview", font=(FONT, 10), rowheight=24)
        style.configure("Goals.Treeview.Heading", font=(FONT, 10, "bold"))
        self.list = ttk.Treeview(body, style="Goals.Treeview", columns=("goal", "time", "result"), show="headings",
                                 height=14, selectmode="browse")
        for name, text, width in (("goal", "Goal", 50), ("time", "Date and time", 150), ("result", "Result", 320)):
            self.list.heading(name, text=text)
            self.list.column(name, width=width, anchor="w")
        self.list.tag_configure("yes", foreground=GREEN)
        self.list.tag_configure("no", foreground=RED)
        self.list.pack(side="left", fill="y")
        bar = ttk.Scrollbar(body, command=self.list.yview)
        bar.pack(side="left", fill="y")
        self.list.configure(yscrollcommand=bar.set)
        self.list.bind("<<TreeviewSelect>>", lambda e: self._show())
        self.view = tk.Canvas(body, width=640, height=360, bg="#1F2937", highlightthickness=0)
        self.view.pack(side="left", padx=(12, 0))
        tk.Label(self, text="All goals: " + ctl.goals_csv, bg=PANEL, fg=MUTED, font=(FONT, 10), anchor="w").pack(
            fill="x", padx=12, pady=(6, 10))
        self._refresh()

    def _refresh(self):
        try:
            info = os.stat(self.ctl.goals_csv)
            stamp = info.st_mtime, info.st_size
        except OSError:
            stamp = 0
        if stamp != self.stamp:
            self.stamp = stamp
            self._fill(self.ctl.history())
        self.after(1000, self._refresh)

    def _fill(self, rows):
        good = sum(r["recorded"] == "yes" for r in rows)
        self.summary.config(text="%d recorded by the GameController,  %d not recorded" % (good, len(rows) - good)
                            if rows else "No goals yet.")
        chosen = self.list.selection()
        newest = not chosen or chosen[0] == (self.list.get_children() or [""])[0]
        self.list.delete(*self.list.get_children())
        self.rows = {}
        for r in rows[:SHOWN]:
            yes = r["recorded"] == "yes"
            item = self.list.insert("", "end", iid="%s %s %s" % (r["goal"], r["date"], r["time"]), tags=("yes" if yes else "no",),
                                    values=(r["goal"], r["date"] + "  " + r["time"],
                                            "Recorded" if yes else "Not recorded: " + short(r["reason"])))
            self.rows[item] = r
        items = self.list.get_children()
        if items:  # a new goal is shown at once, except while an older one is looked at
            self.list.selection_set(items[0] if newest or chosen[0] not in self.rows else chosen[0])

    def _show(self):
        chosen = self.list.selection()
        if not chosen:
            return
        self.view.delete("all")
        path = self.ctl.photo_file(self.rows[chosen[0]])
        try:
            img = Image.open(path).convert("RGB") if path else None
        except (OSError, ValueError):
            img = None
        if img is None:
            self.view.create_text(320, 180, text="The picture was deleted.", fill="white", font=(FONT, 14))
            return
        self.photo = ImageTk.PhotoImage(img.resize((640, 360), Image.BICUBIC))
        self.view.create_image(0, 0, anchor="nw", image=self.photo)
