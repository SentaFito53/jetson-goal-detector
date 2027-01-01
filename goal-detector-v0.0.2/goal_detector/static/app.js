/* Goal Detector GUI — plain JavaScript, no build step, no internet needed. */
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var state = { status: null, events: [], calib: null, marking: false, points: [], video: true,
                selEvent: null, selFrame: 1, lastGoals: null, bannerTimer: null };

  // ------------------------------------------------------------------ helpers
  function api(method, url, body) {
    var opt = { method: method, headers: {} };
    if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
    return fetch(url, opt).then(function (r) {
      return r.json().then(function (j) { if (!r.ok) throw new Error(j.error || r.statusText); return j; });
    });
  }
  function toast(msg) {
    var t = $("toast"); t.textContent = msg; t.hidden = false;
    clearTimeout(toast._t); toast._t = setTimeout(function () { t.hidden = true; }, 2600);
  }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function fmtUptime(s) { var h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60); return h + "h " + m + "m"; }
  function setPill(el, cls, text) { el.className = "pill " + (cls || ""); el.textContent = text; }

  // ------------------------------------------------------------------ tabs
  Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (b) {
    b.addEventListener("click", function () { showTab(b.getAttribute("data-tab")); });
  });
  function showTab(name) {
    Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (b) {
      var on = b.getAttribute("data-tab") === name; b.classList.toggle("active", on); b.setAttribute("aria-selected", on);
    });
    ["status", "calib", "events", "settings"].forEach(function (t) { $("tab-" + t).hidden = t !== name; });
    if (name === "events") loadEvents();
    if (name === "settings") loadSettings();
    if (name !== "calib" && state.marking) stopMarking();
  }

  // ------------------------------------------------------------------ video (pause = Jetson stops encoding)
  function setVideo(on) {
    state.video = on;
    $("stream").src = on ? "/stream.mjpg?t=" + Date.now() : "";
    $("pausedMsg").hidden = on;
    $("videoBtn").textContent = on ? "Pause video" : "Show video";
  }
  $("videoBtn").addEventListener("click", function () { setVideo(!state.video); });
  $("resumeBtn").addEventListener("click", function () { setVideo(true); });
  document.addEventListener("visibilitychange", function () {
    if (document.hidden) { $("stream").src = ""; }
    else if (state.video) { $("stream").src = "/stream.mjpg?t=" + Date.now(); poll(); }
  });

  // ------------------------------------------------------------------ status polling
  function poll() {
    if (document.hidden) return;
    api("GET", "/api/status").then(renderStatus).catch(function () {
      setPill($("statePill"), "bad", "Offline");
    });
  }
  setInterval(poll, 1000);

  var STATE_TEXT = { IDLE: ["", "Not monitoring"], LOCKED: ["warn", "Waiting for ball to leave zone"],
    READY: ["ok", "Ready"], CONFIRMING: ["warn", "Ball in zone…"], NO_ZONE: ["bad", "No goal zone"] };

  function renderStatus(s) {
    state.status = s;
    $("devName").textContent = s.device_name; $("version").textContent = s.version;
    var st = STATE_TEXT[s.state] || ["", s.state];
    setPill($("statePill"), st[0], st[1]);
    if (!s.gc.enabled) setPill($("gcPill"), "", "GC off");
    else if (s.gc.last && s.gc.last.status === "failed") setPill($("gcPill"), "bad", "GC send failed");
    else setPill($("gcPill"), "ok", "GC " + s.gc.host);

    var arm = $("armBtn");
    arm.textContent = s.armed ? "Stop monitoring" : "Start monitoring";
    arm.className = "btn " + (s.armed ? "btn-stop" : "btn-primary");

    $("sCam").textContent = s.camera.connected ? s.camera.fps + " fps" : "offline";
    $("sDet").textContent = s.detector.fps + " fps";
    $("sInf").textContent = s.detector.infer_ms + " ms";
    $("sBall").textContent = s.ball ? s.ball.conf.toFixed(2) : "—";
    $("sGoals").textContent = s.goals;

    if (state.lastGoals !== null && s.goals > state.lastGoals) {
      showBanner("detected at " + s.last_goal + (s.gc.enabled ? " · sending to GameController" : " · GameController sending is off"));
      if (!$("tab-events").hidden) setTimeout(loadEvents, 800);
    }
    state.lastGoals = s.goals;

    $("warnings").innerHTML = s.warnings.map(function (w) { return '<div class="warn-box">' + esc(w) + "</div>"; }).join("");

    var sys = s.system || {}, t = sys.temps || {}, mem = sys.mem;
    var rows = [
      ["Backend", s.detector.backend], ["Model", s.detector.model_file + " (" + s.detector.input_size + "px, " + s.detector.output_format + ")"],
      ["Camera", s.camera.connected ? s.camera.size.join("×") + " · source " + s.camera.source : "not connected"],
      ["Goal zone", s.calibrated ? "set (" + (s.calibration.updated || "") + ")" : "not set"],
      ["Last GC send", s.gc.last ? "#" + s.gc.last.id + " " + s.gc.last.status + " " + s.gc.last.time + (s.gc.last.message ? " — " + s.gc.last.message : "") : "—"],
      null,
      ["Device", sys.device || "—"], ["L4T", sys.l4t || "—"],
      ["CPU", (sys.cpu_pct != null ? sys.cpu_pct + "%" : "—") + (t.cpu != null ? " · " + t.cpu + " °C" : "")],
      ["GPU", (sys.gpu_pct != null ? sys.gpu_pct + "%" : "—") + (t.gpu != null ? " · " + t.gpu + " °C" : "")],
      ["Memory", mem ? mem.used_mb + " / " + mem.total_mb + " MB" + (mem.swap_used_mb ? " (+" + mem.swap_used_mb + " MB swap)" : "") : "—"],
      ["Uptime", fmtUptime(sys.uptime_s || 0)], ["Video viewers", s.stream_clients]
    ];
    $("statusList").innerHTML = rows.map(function (r) {
      return r ? "<dt>" + esc(r[0]) + "</dt><dd>" + esc(r[1]) + "</dd>" : '<div class="sep"></div>';
    }).join("");

    if (!state.marking) { state.calib = s.calibration; drawOverlay(); renderCalibInfo(); }
  }

  function showBanner(text) {
    $("goalBannerText").textContent = text; $("goalBanner").hidden = false;
    clearTimeout(state.bannerTimer);
    state.bannerTimer = setTimeout(function () { $("goalBanner").hidden = true; }, 4000);
  }

  $("armBtn").addEventListener("click", function () {
    var on = !(state.status && state.status.armed);
    api("POST", "/api/monitor", { on: on }).then(function () { toast(on ? "Monitoring started" : "Monitoring stopped"); poll(); })
      .catch(function (e) { toast(e.message); });
  });
  $("restartBtn").addEventListener("click", function () {
    if (!confirm("Restart the goal detector service?")) return;
    api("POST", "/api/restart").then(function () { toast("Restarting… the page reconnects in a few seconds"); })
      .catch(function (e) { toast(e.message); });
    setTimeout(function () { if (state.video) setVideo(true); }, 6000);
  });

  // ------------------------------------------------------------------ calibration
  var STEP_LABELS = ["base of the left post", "base of the right post", "back-right corner", "back-left corner"];

  function drawOverlay() {
    var svg = $("overlay");
    var pts = state.marking ? state.points : ((state.calib && state.calib.points) || []);
    if (!state.marking) { svg.innerHTML = ""; return; }  // the saved zone is drawn into the video by the Jetson
    var html = "";
    if (pts.length > 1) {
      html += '<polyline points="' + pts.map(function (p) { return p[0] + "," + p[1]; }).join(" ") +
        (pts.length >= 3 ? " " + pts[0][0] + "," + pts[0][1] : "") +
        '" fill="rgba(37,99,235,0.18)" stroke="#2563EB" stroke-width="0.006" vector-effect="non-scaling-stroke" style="stroke-width:3px"/>';
    }
    svg.innerHTML = html;
    // numbered markers as HTML so they stay round at any aspect ratio
    Array.prototype.forEach.call(document.querySelectorAll(".mk"), function (m) { m.remove(); });
    pts.forEach(function (p, i) {
      var d = document.createElement("div");
      d.className = "mk"; d.textContent = i + 1;
      d.style.cssText = "position:absolute;left:" + (p[0] * 100) + "%;top:" + (p[1] * 100) + "%;width:24px;height:24px;margin:-12px 0 0 -12px;border-radius:12px;background:#2563EB;color:#fff;font:700 12px/24px sans-serif;text-align:center;box-shadow:0 0 0 2px #fff;pointer-events:none";
      $("imgwrap").appendChild(d);
    });
  }

  function renderCalibInfo() {
    var n = state.points.length;
    Array.prototype.forEach.call($("calibSteps").children, function (li, i) {
      li.className = state.marking ? (i < n ? "done" : (i === n ? "now" : "")) : "";
    });
    var saved = state.calib && state.calib.points && state.calib.points.length >= 3;
    $("calibInfo").textContent = state.marking
      ? (n < 4 ? "Click the " + STEP_LABELS[n] + " on the video." : "4 points set. Check the outline and press Save zone.")
      : (saved ? "Saved zone: " + state.calib.points.length + " points, " + (state.calib.updated || "") : "No zone saved yet.");
    $("calibHint").hidden = !state.marking;
    $("calibHint").textContent = n < 4 ? "Step " + (n + 1) + " of 4 — click the " + STEP_LABELS[n] : "Done — press Save zone";
    $("calibUndo").disabled = !state.marking || n === 0;
    $("calibCancel").disabled = !state.marking;
    $("calibSave").disabled = !state.marking || n < 4;
    $("calibStart").disabled = state.marking;
    $("imgwrap").classList.toggle("marking", state.marking);
  }

  function stopMarking() {
    state.marking = false; state.points = [];
    Array.prototype.forEach.call(document.querySelectorAll(".mk"), function (m) { m.remove(); });
    drawOverlay(); renderCalibInfo();
  }

  $("calibStart").addEventListener("click", function () {
    if (!state.video) setVideo(true);
    state.marking = true; state.points = []; drawOverlay(); renderCalibInfo();
  });
  $("calibUndo").addEventListener("click", function () { state.points.pop(); drawOverlay(); renderCalibInfo(); });
  $("calibCancel").addEventListener("click", stopMarking);
  $("calibSave").addEventListener("click", function () {
    api("POST", "/api/calibration", { points: state.points }).then(function (r) {
      state.calib = r.calibration; stopMarking(); toast("Goal zone saved"); poll();
    }).catch(function (e) { toast(e.message); });
  });
  $("calibClear").addEventListener("click", function () {
    if (!confirm("Clear the saved goal zone? Goals cannot be detected without it.")) return;
    api("POST", "/api/calibration", { points: [] }).then(function () { stopMarking(); toast("Goal zone cleared"); poll(); });
  });
  $("imgwrap").addEventListener("click", function (ev) {
    if (!state.marking || state.points.length >= 4) return;
    var r = $("stream").getBoundingClientRect();
    if (!r.width || !r.height) return;
    var x = (ev.clientX - r.left) / r.width, y = (ev.clientY - r.top) / r.height;
    if (x < 0 || x > 1 || y < 0 || y > 1) return;
    state.points.push([Math.round(x * 10000) / 10000, Math.round(y * 10000) / 10000]);
    drawOverlay(); renderCalibInfo();
  });

  // ------------------------------------------------------------------ events
  function result(e) {
    if (e.result) return { status: e.result.recorded ? "sent" : "failed", text: e.result.recorded ? "recorded" : "not recorded", message: e.result.reason };
    return { status: "disabled", text: "waiting", message: "" };
  }
  function loadEvents() {
    api("GET", "/api/events").then(function (list) {
      state.events = list;
      if (!list.length) { $("eventList").innerHTML = '<p class="muted">No goals yet.</p>'; $("viewer").hidden = true; return; }
      if (state.selEvent === null || !list.some(function (e) { return e.id === state.selEvent; })) { state.selEvent = list[0].id; state.selFrame = list[0].frames || 1; }
      $("eventList").innerHTML = list.map(function (e) {
        var gc = result(e);
        return '<button type="button" class="event' + (e.id === state.selEvent ? " active" : "") + '" data-id="' + e.id + '">' +
          '<span class="id">#' + e.id + "</span><span><div>" + esc(e.time) + '</div><div class="meta">conf ' +
          (e.confidence != null ? e.confidence.toFixed(2) : "—") + " · " + esc(e.method) + "</div></span>" +
          '<span class="chip ' + esc(gc.status) + '" title="' + esc(gc.message || "") + '">' + esc(gc.text) + "</span></button>";
      }).join("");
      Array.prototype.forEach.call(document.querySelectorAll(".event"), function (b) {
        b.addEventListener("click", function () {
          state.selEvent = +b.getAttribute("data-id");
          var e = state.events.filter(function (x) { return x.id === state.selEvent; })[0];
          state.selFrame = (e && e.frames) || 1; loadEvents();
        });
      });
      renderViewer();
    });
  }
  function renderViewer() {
    var e = state.events.filter(function (x) { return x.id === state.selEvent; })[0];
    if (!e || !e.frames) { $("viewer").hidden = true; return; }
    $("viewer").hidden = false;
    $("viewerImg").src = "/api/events/" + e.id + "/" + state.selFrame + ".jpg";
    var html = "";
    for (var i = 1; i <= e.frames; i++) {
      html += '<button type="button" data-f="' + i + '" class="' + (i === state.selFrame ? "active" : "") + '" aria-label="Frame ' + i + '">' +
        '<img src="/api/events/' + e.id + "/" + i + '.jpg" alt=""></button>';
    }
    $("thumbs").innerHTML = html;
    Array.prototype.forEach.call($("thumbs").children, function (b) {
      b.addEventListener("click", function () { state.selFrame = +b.getAttribute("data-f"); renderViewer(); });
    });
    var gc = result(e);
    $("viewerInfo").textContent = "Goal #" + e.id + " · frame " + state.selFrame + "/" + e.frames + " · GameController: " +
      gc.text + (gc.message ? " (" + gc.message + ")" : "");
  }
  $("clearEvents").addEventListener("click", function () {
    if (!confirm("Delete all saved goal events and their pictures?")) return;
    api("POST", "/api/events/clear").then(function () { state.selEvent = null; loadEvents(); toast("Events deleted"); });
  });

  // ------------------------------------------------------------------ settings
  var form = $("settingsForm");
  function loadSettings() {
    api("GET", "/api/config").then(function (cfg) {
      Array.prototype.forEach.call(form.elements, function (el) {
        if (!el.name || el.name.indexOf(".") < 0) return;
        var k = el.name.split("."), v = cfg[k[0]] ? cfg[k[0]][k[1]] : undefined;
        if (el.type === "checkbox") el.checked = !!v; else el.value = v == null ? "" : v;
      });
      $("confOut").textContent = form.elements["model.conf_threshold"].value;
      $("saveOut").textContent = "";
    });
  }
  form.elements["model.conf_threshold"].addEventListener("input", function (e) { $("confOut").textContent = e.target.value; });
  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    var patch = {};
    Array.prototype.forEach.call(form.elements, function (el) {
      if (!el.name || el.name.indexOf(".") < 0) return;
      var k = el.name.split(".");
      patch[k[0]] = patch[k[0]] || {};
      patch[k[0]][k[1]] = el.type === "checkbox" ? el.checked : el.value;
    });
    api("POST", "/api/config", patch).then(function (r) {
      $("saveOut").textContent = r.changed.length ? (r.restart_required ? "Saved. Restart the service to apply all changes." : "Saved and applied.") : "Nothing changed.";
      toast(r.changed.length ? "Settings saved" : "Nothing changed"); poll();
    }).catch(function (e) { $("saveOut").textContent = "Error: " + e.message; });
  });
  $("gcCheck").addEventListener("click", function () {
    $("gcCheckOut").textContent = "Testing… (save first if you changed the address)";
    api("POST", "/api/gc/check").then(function (r) {
      $("gcCheckOut").textContent = r.ok ? "OK — reachable in " + r.ms + " ms" : "Failed: " + r.message;
    });
  });

  // ------------------------------------------------------------------ start
  window.addEventListener("resize", drawOverlay);
  setVideo(true);
  poll();
})();
