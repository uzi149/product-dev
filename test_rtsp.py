"""Check that a Dahua NVR's RTSP streams can be read from this PC.

    python test_rtsp.py --ip 192.168.1.108 --user viewer --channels 1-4
    
    RtSP Url:

The password is asked for at a prompt (not shown, not kept in shell history), or read from the
RTSP_PASSWORD environment variable. For each channel it:

1. checks that the NVR answers on the RTSP port,
2. reads the stream details with ffprobe (codec, size, frame rate),
3. saves one picture, so you can see which camera is on which channel.

It stops at the first wrong-password answer: Dahua locks the account after about 5 failed logins.
Needs ffmpeg and ffprobe on PATH. Standard library only.
"""

import argparse
import getpass
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

TIMEOUT_US = "5000000"  # FFmpeg gives up after 5 s without data
_CREDENTIALS = re.compile(r"(rtsps?://)[^/@\s]+@", re.IGNORECASE)


class AuthError(Exception):
    pass


def parse_channels(text: str) -> list[int]:
    """'1-4,6' -> [1, 2, 3, 4, 6]"""
    channels: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            first, last = (int(x) for x in part.split("-", 1))
            channels.extend(range(first, last + 1))
        elif part:
            channels.append(int(part))
    return channels


def build_url(user: str, password: str, ip: str, port: int, channel: int, subtype: int) -> str:
    return (
        f"rtsp://{quote(user, safe='')}:{quote(password, safe='')}@{ip}:{port}"
        f"/cam/realmonitor?channel={channel}&subtype={subtype}"
    )


def mask(text: str) -> str:
    return _CREDENTIALS.sub(r"\1***@", text)


def check_port(ip: str, port: int) -> str | None:
    """None when something answers on ip:port, else the reason in plain words."""
    try:
        with socket.create_connection((ip, port), timeout=3):
            return None
    except socket.timeout:
        return (
            "no answer (timed out): wrong IP address, or this PC is not on the same network "
            "as the NVR"
        )
    except ConnectionRefusedError:
        return "connection refused: the NVR is there, but RTSP is not on this port"
    except OSError as error:
        return f"cannot reach {ip}:{port}: {error}"


def explain(stderr: str) -> str:
    text = mask(stderr)
    if "401" in text or "Unauthorized" in text:
        raise AuthError(
            "wrong user name or password, or this user has no Live permission (401)"
        )
    if "404" in text or "Not Found" in text:
        return "this channel does not exist on the NVR (404)"
    if "400" in text or "Bad Request" in text:
        return "the NVR refused the request (400): check the channel number"
    if "timed out" in text.lower() or "10060" in text:
        return "the NVR stopped answering (timed out)"
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else "unknown error"


def probe(ffprobe: str, url: str) -> dict:
    command = [
        ffprobe, "-v", "error", "-rtsp_transport", "tcp", "-timeout", TIMEOUT_US,
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,profile,width,height,avg_frame_rate,pix_fmt",
        "-of", "json", url,
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=25)
    except subprocess.TimeoutExpired:
        raise RuntimeError("ffprobe got no answer within 25 s") from None
    if result.returncode != 0:
        raise RuntimeError(explain(result.stderr))
    streams = json.loads(result.stdout or "{}").get("streams", [])
    if not streams:
        raise RuntimeError("the stream has no video")
    return streams[0]


def snapshot(ffmpeg: str, url: str, path: Path) -> float:
    """Saves one frame as JPEG; returns the seconds it took."""
    command = [
        ffmpeg, "-v", "error", "-rtsp_transport", "tcp", "-timeout", TIMEOUT_US,
        "-i", url, "-frames:v", "1", "-q:v", "3", "-y", str(path),
    ]
    started = time.monotonic()
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=25)
    except subprocess.TimeoutExpired:
        raise RuntimeError("no picture within 25 s") from None
    if result.returncode != 0 or not path.exists():
        raise RuntimeError(explain(result.stderr))
    return time.monotonic() - started


def fps_of(rate: str) -> float:
    try:
        num, den = (float(x) for x in rate.split("/"))
        return num / den if den else 0.0
    except ValueError:
        return 0.0


def advice(stream: dict) -> list[str]:
    notes = []
    codec = stream.get("codec_name", "?")
    if codec != "h264":
        notes.append(
            f"codec is {codec}: on the NVR set this stream to H.264 with Smart Codec off "
            "(Camera > Encode), otherwise every clip is re-encoded and may not play in the browser"
        )
    if stream.get("pix_fmt") not in ("yuv420p", "yuvj420p", None):
        notes.append(f"pixel format {stream.get('pix_fmt')}: clips will be re-encoded")
    if (stream.get("width") or 0) > 1280:
        notes.append("large picture: use the substream (--subtype 1) for this app")
    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description="Test RTSP access to a Dahua NVR.")
    parser.add_argument("--ip", required=True, help="the NVR's local IP address")
    parser.add_argument("--port", type=int, default=554, help="RTSP port (default 554)")
    parser.add_argument("--user", required=True, help="NVR user name")
    parser.add_argument("--channels", default="1", help="e.g. 1, 1-4 or 1,3,5 (default 1)")
    parser.add_argument(
        "--subtype", type=int, default=1, choices=(0, 1), help="1 = substream (default), 0 = main"
    )
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "data" / "rtsp-snapshots",
        help="folder for the test pictures",
    )
    parser.add_argument(
        "--show-urls", action="store_true",
        help="print the working URLs with the password, ready to paste into the app",
    )
    args = parser.parse_args()

    ffprobe, ffmpeg = shutil.which("ffprobe"), shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        print("ffmpeg/ffprobe not found on PATH. Install FFmpeg first.")
        return 1

    password = os.environ.get("RTSP_PASSWORD") or getpass.getpass(f"Password for {args.user}: ")
    channels = parse_channels(args.channels)

    print(f"\n1. Is the NVR reachable at {args.ip}:{args.port}?")
    problem = check_port(args.ip, args.port)
    if problem:
        print(f"   NO - {problem}")
        return 1
    print("   yes")

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"\n2. Reading channels {channels} (subtype {args.subtype})")
    for channel in channels:
        url = build_url(args.user, password, args.ip, args.port, channel, args.subtype)
        print(f"\n   Channel {channel}: {mask(url)}")
        try:
            stream = probe(ffprobe, url)
            picture = args.out / f"channel-{channel:02d}.jpg"
            seconds = snapshot(ffmpeg, url, picture)
        except AuthError as error:
            print(f"   FAILED - {error}")
            print(
                "\n   Stopped here so the account is not locked (Dahua locks it after about 5 "
                "wrong logins).\n   Check the user name and password, then run again."
            )
            return 1
        except RuntimeError as error:
            print(f"   FAILED - {error}")
            rows.append((channel, "failed", str(error), url))
            continue
        fps = fps_of(stream.get("avg_frame_rate", "0/0"))
        print(
            f"   OK - {stream.get('codec_name')} {stream.get('profile', '')}, "
            f"{stream.get('width')}x{stream.get('height')}, {fps:.0f} fps, "
            f"first picture in {seconds:.1f} s"
        )
        print(f"   picture: {picture}")
        for note in advice(stream):
            print(f"   ! {note}")
        rows.append((channel, "ok", "", url))

    working = [row for row in rows if row[1] == "ok"]
    print(f"\n3. Result: {len(working)} of {len(channels)} channel(s) work")
    if working:
        print("   Add each one in the app (Cameras > Add camera, type RTSP):")
        for channel, _, _, url in working:
            print(f"   channel {channel}: {url if args.show_urls else mask(url)}")
        if not args.show_urls:
            print(
                "   (*** = user:password. Run again with --show-urls to print them in full;"
                " special characters in the password must stay percent-encoded.)"
            )
        print(f"   Look at the pictures in {args.out} to see which camera is which.")
    return 0 if len(working) == len(channels) else 1


if __name__ == "__main__":
    sys.exit(main())
