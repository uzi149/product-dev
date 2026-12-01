"""Watch live camera streams (RTSP) in the browser or in a window.

    python view_rtsp.py --ip 192.168.1.108 --user viewer --channels 1-4          # browser grid
    python view_rtsp.py --ip 192.168.10.11 --user sentinal --channels 1 --window   # ffplay window
    python view_rtsp.py --url "rtsp://user:pass@192.168.1.20:554/stream1"        # any RTSP camera

The password is asked for at a prompt, or read from the RTSP_PASSWORD environment variable
(same as test_rtsp.py). Before opening anything it logs in once on the first camera, so a wrong
password costs one failed login, not one per channel (Dahua locks the account after about 5).

Browser mode: FFmpeg turns each stream into JPEG frames and a small web server on this PC shows
them all on one page (http://localhost:8090). By default only this PC can open the page; use
--host 0.0.0.0 to let other PCs on the network watch (the page has no password).

Window mode: one ffplay window per camera. Press q or Esc in a window to close it.

Needs ffmpeg, ffprobe and ffplay on PATH. Standard library only, plus test_rtsp.py next to it.
"""

import argparse
import html
import json
import os
import getpass
import shutil
import subprocess
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from test_rtsp import AuthError, build_url, check_port, explain, mask, parse_channels, probe

TIMEOUT_US = "5000000"  # FFmpeg gives up after 5 s without data
RETRY_SECONDS = 5
SOI, EOI = b"\xff\xd8", b"\xff\xd9"  # start and end of a JPEG picture
# On Windows, keep Ctrl+C away from the FFmpeg children so this script decides when they stop.
NEW_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


def is_rtsp(url: str) -> bool:
    return url.lower().startswith(("rtsp://", "rtsps://"))


def input_options(url: str, player: bool = False) -> list[str]:
    """Low-latency RTSP options; a local file (for testing) is played at real speed, looping."""
    if is_rtsp(url):
        return [
            "-rtsp_transport", "tcp", "-timeout", TIMEOUT_US,
            "-fflags", "nobuffer", "-flags", "low_delay",
        ]
    if "://" not in url:
        return ["-loop", "0"] if player else ["-re", "-stream_loop", "-1"]
    return []


class LiveStream:
    """Keeps the newest JPEG of one camera, read from FFmpeg in a background thread.

    It reconnects when the stream drops, but stops for good on a wrong password so the
    account is not locked.
    """

    def __init__(self, name: str, url: str, ffmpeg: str, fps: int, width: int):
        self.name, self.url = name, url
        self._ffmpeg, self._fps, self._width = ffmpeg, fps, width
        self._frame: bytes | None = None
        self._seq = 0
        self._changed = threading.Condition()
        self._process: subprocess.Popen | None = None
        self.stopped = threading.Event()
        self.status = "connecting"
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.stopped.set()
        if self._process and self._process.poll() is None:
            self._process.kill()
        with self._changed:
            self._changed.notify_all()

    def latest(self) -> bytes | None:
        return self._frame

    def wait_frame(self, after_seq: int, timeout: float = 5.0) -> tuple[int, bytes | None]:
        """Waits for a frame newer than after_seq; returns (seq, frame)."""
        with self._changed:
            self._changed.wait_for(
                lambda: self._seq != after_seq or self.stopped.is_set(), timeout
            )
            return self._seq, self._frame

    def _command(self) -> list[str]:
        filters = []
        if self._fps:
            filters.append(f"fps={self._fps}")
        if self._width:
            filters.append(f"scale='min({self._width},iw)':-2")
        command = [self._ffmpeg, "-v", "error", "-nostdin", *input_options(self.url),
                   "-i", self.url, "-an"]
        if filters:
            command += ["-vf", ",".join(filters)]
        return command + ["-c:v", "mjpeg", "-q:v", "5", "-f", "image2pipe", "-"]

    def _run(self) -> None:
        while not self.stopped.is_set():
            self._set_status("connecting")
            errors = self._read_until_closed()
            if self.stopped.is_set():
                return
            try:
                reason = explain(errors) if errors.strip() else "the stream ended"
            except AuthError as error:
                self._set_status(f"stopped: {error}")
                return
            self._set_status(f"lost ({reason}), retrying in {RETRY_SECONDS} s")
            self.stopped.wait(RETRY_SECONDS)

    def _read_until_closed(self) -> str:
        """Runs FFmpeg until the stream ends; returns what it wrote on stderr."""
        process = subprocess.Popen(
            self._command(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, creationflags=NEW_GROUP,
        )
        self._process = process
        errors: list[str] = []
        drain = threading.Thread(
            target=lambda: errors.extend(
                line.decode("utf-8", "replace") for line in process.stderr
            ),
            daemon=True,
        )
        drain.start()

        buffer = bytearray()
        while chunk := process.stdout.read1(65536):
            buffer += chunk
            while True:
                start = buffer.find(SOI)
                if start < 0:
                    del buffer[:-1]  # keep a last 0xFF in case the marker was cut in two
                    break
                end = buffer.find(EOI, start + 2)
                if end < 0:
                    del buffer[:start]
                    break
                self._publish(bytes(buffer[start:end + 2]))
                del buffer[:end + 2]
        process.wait()
        drain.join(timeout=2)
        return "".join(errors[-20:])

    def _publish(self, frame: bytes) -> None:
        with self._changed:
            self._frame = frame
            self._seq += 1
            self._changed.notify_all()
        if self.status != "live":
            self._set_status("live")

    def _set_status(self, status: str) -> None:
        if status != self.status:
            print(f"   {self.name}: {status}")
        self.status = status


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Live cameras</title>
<style>
  body {{ margin: 0; background: #111; color: #ddd; font: 14px system-ui, sans-serif; }}
  header {{ padding: 10px 16px; color: #999; }}
  main {{ display: grid; gap: 8px; padding: 0 8px 8px;
         grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); }}
  figure {{ margin: 0; background: #000; position: relative; cursor: zoom-in; }}
  img {{ display: block; width: 100%; aspect-ratio: 16 / 9; object-fit: contain; }}
  figcaption {{ position: absolute; left: 0; top: 0; padding: 4px 8px;
               background: rgba(0, 0, 0, .6); }}
  .status {{ color: #e9a23b; }}
  .status.live {{ color: #5bd45b; }}
</style></head>
<body>
<header>{count} camera(s) &middot; click a picture for full screen &middot;
stop with Ctrl+C in the terminal</header>
<main>{tiles}</main>
<script>
  document.querySelectorAll("figure").forEach(f =>
    f.addEventListener("click", () =>
      document.fullscreenElement ? document.exitFullscreen() : f.requestFullscreen()));
  async function refresh() {{
    try {{
      const status = await (await fetch("/status")).json();
      for (const [id, text] of Object.entries(status)) {{
        const el = document.getElementById("status-" + id);
        el.textContent = text;
        el.className = "status" + (text === "live" ? " live" : "");
      }}
    }} catch (e) {{
      document.querySelectorAll(".status").forEach(el => {{
        el.textContent = "viewer stopped"; el.className = "status";
      }});
    }}
  }}
  refresh();
  setInterval(refresh, 2000);
</script>
</body></html>
"""

TILE = """<figure><img src="/stream/{id}" alt="{name}">
<figcaption>{name} &middot; <span class="status" id="status-{id}">connecting</span></figcaption>
</figure>"""


class Viewer(BaseHTTPRequestHandler):
    streams: dict[str, LiveStream] = {}

    def log_message(self, format, *args):  # keep the terminal quiet
        pass

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/":
            tiles = "\n".join(
                TILE.format(id=key, name=html.escape(stream.name))
                for key, stream in self.streams.items()
            )
            page = PAGE.format(count=len(self.streams), tiles=tiles)
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", page.encode())
        elif path == "/status":
            status = {key: stream.status for key, stream in self.streams.items()}
            self._send(HTTPStatus.OK, "application/json", json.dumps(status).encode())
        elif path.startswith("/stream/") and path[8:] in self.streams:
            self._stream(self.streams[path[8:]])
        elif path.startswith("/snapshot/") and path[10:] in self.streams:
            frame = self.streams[path[10:]].latest()
            if frame:
                self._send(HTTPStatus.OK, "image/jpeg", frame)
            else:
                self._send(HTTPStatus.SERVICE_UNAVAILABLE, "text/plain", b"no picture yet")
        else:
            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"not found")

    def _send(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _stream(self, stream: LiveStream) -> None:
        """Sends JPEGs one after another (MJPEG); every browser shows this in an <img>."""
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seq = 0
        try:
            while not stream.stopped.is_set():
                new_seq, frame = stream.wait_frame(seq)
                if new_seq == seq or frame is None:
                    continue
                seq = new_seq
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\n"
                    b"Content-Length: %d\r\n\r\n" % len(frame) + frame + b"\r\n"
                )
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the browser tab was closed


def show_in_browser(ffmpeg: str, cameras: list[tuple[str, str]], args) -> int:
    streams = {
        str(number): LiveStream(name, url, ffmpeg, args.fps, args.width)
        for number, (name, url) in enumerate(cameras, 1)
    }
    Viewer.streams = streams
    try:
        server = ThreadingHTTPServer((args.host, args.http_port), Viewer)
    except OSError as error:
        print(f"Cannot start the web page on port {args.http_port}: {error}")
        print("Another program uses this port; pick another with --http-port.")
        return 1
    server.daemon_threads = True
    for stream in streams.values():
        stream.start()

    local = f"http://localhost:{args.http_port}/"
    print(f"\nLive view: {local}   (Ctrl+C here to stop)")
    if args.host not in ("127.0.0.1", "localhost"):
        print(
            f"   Other PCs can open it at http://<this PC's IP>:{args.http_port}/ - "
            "the page has no password."
        )
    if not args.no_open:
        webbrowser.open(local)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        server.server_close()
        for stream in streams.values():
            stream.stop()
    return 0


def show_in_windows(ffplay: str, cameras: list[tuple[str, str]]) -> int:
    processes = []
    for name, url in cameras:
        command = [
            ffplay, "-v", "error", "-nostats", *input_options(url, player=True),
            "-framedrop", "-an", "-window_title", f"{name} - q to close", url,
        ]
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            errors="replace",
        )
        # print ffplay's errors with the password hidden
        threading.Thread(
            target=lambda p=process, n=name: [
                print(f"   {n}: {mask(line.rstrip())}") for line in p.stderr if line.strip()
            ],
            daemon=True,
        ).start()
        processes.append(process)
    print(
        f"\nOpened {len(processes)} window(s). Press q or Esc in a window to close it; "
        "Ctrl+C here closes all."
    )
    try:
        for process in processes:
            process.wait()
    except KeyboardInterrupt:
        for process in processes:
            if process.poll() is None:
                process.terminate()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch live RTSP camera streams.")
    source = parser.add_argument_group("camera (an NVR by IP, or full URLs)")
    source.add_argument("--ip", help="the NVR's local IP address")
    source.add_argument("--port", type=int, default=554, help="RTSP port (default 554)")
    source.add_argument("--user", help="NVR user name")
    source.add_argument("--channels", default="0", help="e.g. 1, 1-4 or 1,3,5 (default 1)")
    source.add_argument(
        "--subtype", type=int, default=0, choices=(0, 1), help="1 = substream (default), 0 = main"
    )
    source.add_argument(
        "--url", action="append",
        help="a full RTSP URL (or a video file, for testing) instead of --ip; can be repeated",
    )
    view = parser.add_argument_group("view")
    view.add_argument("--window", action="store_true", help="open ffplay windows, not a browser")
    view.add_argument(
        "--host", default="127.0.0.1",
        help="web page address; 0.0.0.0 lets other PCs watch (default: this PC only)",
    )
    view.add_argument("--http-port", type=int, default=8090, help="web page port (default 8090)")
    view.add_argument("--fps", type=int, default=10, help="browser frame rate (default 10, 0 = all)")
    view.add_argument(
        "--width", type=int, default=1280, help="browser picture max width (default 1280, 0 = full)"
    )
    view.add_argument("--no-open", action="store_true", help="don't open the browser by itself")
    args = parser.parse_args()

    if not args.url and not (args.ip and args.user):
        parser.error("give --ip and --user, or --url")

    tools = {name: shutil.which(name) for name in ("ffmpeg", "ffprobe", "ffplay")}
    needed = ["ffprobe", "ffplay" if args.window else "ffmpeg"]
    missing = [name for name in needed if not tools[name]]
    if missing:
        print(f"{', '.join(missing)} not found on PATH. Install FFmpeg first.")
        return 1

    if args.url:
        cameras = [(f"Camera {number}", url) for number, url in enumerate(args.url, 1)]
    else:
        password = os.environ.get("RTSP_PASSWORD") or getpass.getpass(
            f"Password for {args.user}: "
        )
        cameras = [
            (f"Channel {channel}",
             build_url(args.user, password, args.ip, args.port, channel, args.subtype))
            for channel in parse_channels(args.channels)
        ]

    hosts = {
        (parts.hostname, parts.port or 554)
        for parts in (urlsplit(url) for _, url in cameras if is_rtsp(url))
    }
    for host, port in sorted(hosts):
        problem = check_port(host, port)
        if problem:
            print(f"Cannot reach {host}:{port} - {problem}")
            return 1

    # One login first: a wrong password then costs one failed login, not one per channel.
    name, url = cameras[0]
    print(f"Checking {name}: {mask(url)}")
    if is_rtsp(url):
        try:
            stream = probe(tools["ffprobe"], url)
            print(
                f"   OK - {stream.get('codec_name')}, {stream.get('width')}x{stream.get('height')}"
            )
        except AuthError as error:
            print(f"   FAILED - {error}\n   Check the user name and password, then run again.")
            return 1
        except RuntimeError as error:
            print(f"   ! {error} (opening it anyway)")

    if args.window:
        return show_in_windows(tools["ffplay"], cameras)
    return show_in_browser(tools["ffmpeg"], cameras, args)


if __name__ == "__main__":
    sys.exit(main())
