"""Entry point: python3 -m goal_detector [--config config/config.json]"""

import argparse
import logging
import os
import signal
import sys
import threading

from . import __version__
from .config import ConfigStore
from .pipeline import Pipeline
from .web import WebServer

EXIT_RESTART = 3


def main():
    parser = argparse.ArgumentParser(description="RoboCup Goal Detector v" + __version__)
    parser.add_argument("--config", default="config/config.json", help="path to config.json")
    parser.add_argument("--source", default=None, help="override camera source (index, file or URL)")
    parser.add_argument("--backend", default=None, choices=["auto", "tensorrt", "opencv", "mock"],
                        help="override detector backend")
    parser.add_argument("--port", type=int, default=None, help="override web port")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("main")
    log.info("Goal Detector v%s starting (python %s)", __version__, sys.version.split()[0])

    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(root, args.config)
    store = ConfigStore(cfg_path, root)

    overrides = {}
    if args.source is not None:
        src = args.source
        if not src.isdigit() and os.path.exists(src):
            src = os.path.abspath(src)
        overrides.setdefault("camera", {})["source"] = int(src) if src.isdigit() else src
    if args.backend is not None:
        overrides.setdefault("model", {})["backend"] = args.backend
    if args.port is not None:
        overrides.setdefault("web", {})["port"] = args.port
    store.apply_runtime_overrides(overrides)

    stop = threading.Event()
    exit_code = {"code": 0}

    def request_exit(code=0):
        exit_code["code"] = code
        stop.set()

    def on_signal(signum, frame):
        log.info("signal %s received, stopping", signum)
        request_exit(0)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    pipeline = Pipeline(store)
    pipeline.start()

    web = WebServer(store, pipeline, on_restart=lambda: request_exit(EXIT_RESTART))
    web.start()

    try:
        while not stop.is_set():
            stop.wait(0.5)
    finally:
        log.info("shutting down")
        web.stop()
        pipeline.stop()
    sys.exit(exit_code["code"])


if __name__ == "__main__":
    main()
