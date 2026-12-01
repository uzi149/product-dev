"""Boxes from the vision-language model (step 5.7, ADR 0038): grounding and picking tracks.

Adapted from the reference repository's grounding detector and track matching:

- `grounding_prompt`: the reference wording, chosen there by measuring on Qwen2.5-VL (an explicit
  schema plus the "small, distant, partially occluded" hint finds the most instances; an "output
  [] if none" escape makes the model return empty lists far more often). Measure before changing.
- `parse_boxes`: JSON or, for a cut-off answer, a regex; boxes in the model's coordinate space
  (`bbox_space`) mapped to 0-1 of the picture; the model's repetition loops, near-duplicates and
  "group" boxes dropped.
- `pick_tracks`: each track is shown on its own (two crops side by side, the candidate outlined
  in its surroundings), and one call per track asks whether it itself fits the trigger or
  question (ADR 0043; the reference asked about numbered candidates in one call).

Everything here works on 0-1 boxes, so nothing depends on the size of the picture sent.
"""

import logging
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from shared.model_adapters.images import resize_max_side
from shared.model_adapters.json_output import extract_json
from shared.model_adapters.vlm import VisionLanguageModel, VLMError

log = logging.getLogger(__name__)

# 2: the pick asks, one track per call, whether it itself fits, on outlined crops (ADR 0043).
PROMPT_VERSION = 2
GROUNDING_MAX_TOKENS = 1024
PICK_MAX_TOKENS = 20  # {"fits": false}

Box = tuple[float, float, float, float]  # x1, y1, x2, y2, 0-1 of the picture

_BBOX_PATTERN = re.compile(
    r'"bbox_2d"\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,'
    r'\s*([-\d.]+)\s*\]\s*,?\s*(?:"label"\s*:\s*"([^"]*)")?'
)

# Scene parts the model tends to "find" when asked for objects.
_NOT_OBJECTS = frozenset(
    [
        "wall", "floor", "ceiling", "window", "road", "ground", "sky", "grass", "room",
        "building", "hair", "face", "head", "hand", "shirt", "clothing", "shadow", "light",
        "background",
    ]
)  # fmt: skip

NMS_IOU = 0.6  # same-label boxes overlapping more are one
_CROSS_LABEL_IOU = 0.75  # a person in front of a car is two objects
_REPETITION_MIN_RUN = 5
_MIN_SIDE = 0.004  # boxes thinner than this share of the picture are noise
_GROUP_CONTAINMENT = 0.9


@dataclass(frozen=True)
class Detection:
    label: str
    box: Box


def bbox_space(model: str, setting: str = "auto") -> str:
    """Coordinate space of the model's boxes: "pixel" or "norm1000".

    Qwen2/2.5-VL answer in pixels of the picture they were sent; Qwen3 and later on a 0-1000
    grid whatever the picture's size.
    """
    if setting in ("pixel", "norm1000"):
        return setting
    name = model.lower()
    return "pixel" if ("qwen2" in name or "qwen-2" in name) else "norm1000"


def grounding_prompt(labels: Sequence[str]) -> str:
    """Ask for every instance of `labels`; with none, every distinct object."""
    if labels:
        task = f"Locate every instance of the following objects in the image: {', '.join(labels)}."
        names = "Use the object names given above as labels."
    else:
        task = (
            "Locate every distinct object in the image (people, vehicles, animals and other "
            "salient objects)."
        )
        names = "Use short, common, singular nouns as labels."
    return (
        f"{task} Include small, distant and partially occluded ones, one box per individual. "
        'Output their bbox coordinates in JSON format as a list of {"bbox_2d": [x1, y1, x2, y2], '
        f'"label": "<object name>"}}. {names}'
    )


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _raw_boxes(text: str) -> list[tuple[list, str]]:
    parsed = extract_json(text, expect=list)
    found = []
    if isinstance(parsed, list):
        found = [
            (item["bbox_2d"], str(item.get("label") or "object"))
            for item in parsed
            if isinstance(item, dict)
            and isinstance(item.get("bbox_2d"), list)
            and len(item["bbox_2d"]) == 4
        ]
    if found:
        return found
    # Cut off or slightly broken (the first complete list may then be one box's numbers): keep
    # what can be read.
    return [
        ([float(v) for v in m.groups()[:4]], m.group(5) or "object")
        for m in _BBOX_PATTERN.finditer(text)
    ]


def parse_boxes(
    text: str, width: int, height: int, space: str, wanted: Sequence[str] = ()
) -> list[Detection]:
    """The model's boxes as 0-1 detections. `width` x `height` is the picture as sent (used for
    "pixel" answers). Scene parts (wall, hair…) are dropped unless they were asked for."""
    scale_x, scale_y = (1000.0, 1000.0) if space == "norm1000" else (float(width), float(height))
    boxes: list[tuple[Box, str]] = []
    for raw, label in _raw_boxes(text):
        try:
            x1, y1, x2, y2 = (float(v) for v in raw)
        except (TypeError, ValueError):
            continue
        box = (
            min(1.0, max(0.0, x1 / scale_x)),
            min(1.0, max(0.0, y1 / scale_y)),
            min(1.0, max(0.0, x2 / scale_x)),
            min(1.0, max(0.0, y2 / scale_y)),
        )
        boxes.append((box, label.strip().lower() or "object"))
    boxes = drop_repetition_runs(boxes, _REPETITION_MIN_RUN)
    asked = {w.lower() for w in wanted}
    detections = [
        Detection(label, box)
        for box, label in boxes
        if box[2] - box[0] >= _MIN_SIDE
        and box[3] - box[1] >= _MIN_SIDE
        and (label not in _NOT_OBJECTS or label in asked)
    ]
    return drop_group_boxes(nms(detections, NMS_IOU))


def drop_repetition_runs(boxes: list[tuple[Box, str]], min_run: int) -> list[tuple[Box, str]]:
    """Drop the model's repetition loops.

    A degenerating model keeps writing same-sized boxes that tile a row or a column edge to edge
    (14 "chair" boxes marching across a room), usually with a few stray boxes in the same band. A
    run of `min_run` or more tiling boxes is removed with every other box filling that band.
    """
    if min_run <= 0 or len(boxes) < min_run:
        return boxes
    tol = 0.02

    def similar(a: float, b: float) -> bool:
        return a > 0 and b > 0 and 0.6 <= a / b <= 1.7

    def tiling(a: Box, b: Box) -> str | None:
        if (
            abs(a[1] - b[1]) <= tol
            and abs(a[3] - b[3]) <= tol
            and abs(b[0] - a[2]) <= tol
            and similar(b[2] - b[0], a[2] - a[0])
        ):
            return "row"
        if (
            abs(a[0] - b[0]) <= tol
            and abs(a[2] - b[2]) <= tol
            and abs(b[1] - a[3]) <= tol
            and similar(b[3] - b[1], a[3] - a[1])
        ):
            return "col"
        return None

    runs: list[tuple[int, int, str]] = []
    start, axis = 0, None
    for i in range(1, len(boxes) + 1):
        link = None
        if i < len(boxes) and boxes[i][1] == boxes[i - 1][1]:
            link = tiling(boxes[i - 1][0], boxes[i][0])
        if link is not None and axis in (None, link):
            axis = link
            continue
        if axis is not None and i - start >= min_run:
            runs.append((start, i, axis))
        # The box that broke the run may start a new one with the box before it.
        start, axis = (i - 1, link) if link is not None else (i, None)

    if not runs:
        return boxes
    drop: set[int] = set()
    for s, e, run_axis in runs:
        drop.update(range(s, e))
        run = [boxes[k][0] for k in range(s, e)]
        lo = min(b[0] if run_axis == "row" else b[1] for b in run)
        hi = max(b[2] if run_axis == "row" else b[3] for b in run)
        band = np.mean(run, axis=0)
        for k, (b, _) in enumerate(boxes):
            if run_axis == "row":
                in_band = abs(b[1] - band[1]) <= tol and abs(b[3] - band[3]) <= tol
                centre = (b[0] + b[2]) / 2
            else:
                in_band = abs(b[0] - band[0]) <= tol and abs(b[2] - band[2]) <= tol
                centre = (b[1] + b[3]) / 2
            if in_band and lo <= centre <= hi:
                drop.add(k)
    return [box for k, box in enumerate(boxes) if k not in drop]


def nms(detections: list[Detection], threshold: float) -> list[Detection]:
    """Drop duplicates: the same label above `threshold`; different labels on the same pixels
    (the model writing both "person" and "vehicle") only above a stricter one."""
    cross = max(threshold, _CROSS_LABEL_IOU)
    kept: list[Detection] = []
    for det in detections:
        if all(iou(k.box, det.box) < (threshold if k.label == det.label else cross) for k in kept):
            kept.append(det)
    return kept


def drop_group_boxes(detections: list[Detection]) -> list[Detection]:
    """Drop boxes enclosing two or more boxes of the same label (the model's "group" boxes)."""

    def contains(outer: Box, inner: Box) -> bool:
        ix1, iy1 = max(outer[0], inner[0]), max(outer[1], inner[1])
        ix2, iy2 = min(outer[2], inner[2]), min(outer[3], inner[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area = (inner[2] - inner[0]) * (inner[3] - inner[1])
        return area > 0 and inter / area >= _GROUP_CONTAINMENT

    return [
        det
        for i, det in enumerate(detections)
        if sum(
            1
            for j, other in enumerate(detections)
            if i != j and other.label == det.label and contains(det.box, other.box)
        )
        < 2
    ]


def ground(
    vlm: VisionLanguageModel,
    frame: np.ndarray,
    labels: Sequence[str],
    *,
    image_max_side: int,
    bbox_format: str = "auto",
) -> list[Detection]:
    """The boxes of `labels` in one BGR frame. Raises the VLM's errors."""
    sent = resize_max_side(frame, image_max_side)
    height, width = sent.shape[:2]
    reply = vlm.complete(
        [frame],
        grounding_prompt(labels),
        max_tokens=GROUNDING_MAX_TOKENS,
        image_max_side=image_max_side,
    )
    log.debug("grounding answer: %s", reply.text)
    if reply.image_size is not None:  # the model saw a scaled copy (local model)
        width, height = reply.image_size
    return parse_boxes(reply.text, width, height, bbox_space(vlm.name, bbox_format), labels)


# ---------------------------------------------------------------- picking tracks

_CROP_PAD = 0.15
# A crop shows at least this share of the frame's shorter side, so a small object (a phone is
# about 1 % of the picture) is seen in the hand or on the desk it is in, not as a few pixels.
_MIN_CONTEXT = 0.2
_CROP_SIDE = 448  # longest side of one view, in px (small crops are scaled up to it)
_GAP = 8  # px between the views of one candidate
_OUTLINE = (255, 0, 255)  # magenta: the candidate inside its crop
PICK_VIEWS = 2


def pick_views(
    sightings: Sequence[tuple[int, Box]], n_views: int = PICK_VIEWS
) -> list[tuple[int, Box]]:
    """The clearest sightings of a track, spread in time: the largest box (the closest look),
    then other large ones as far as possible from those already chosen."""

    def area(b: Box) -> float:
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    if not sightings:
        return []
    ranked = sorted(sightings, key=lambda s: area(s[1]), reverse=True)
    views = [ranked[0]]
    big_enough = [s for s in ranked[1:] if area(s[1]) >= 0.6 * area(ranked[0][1])]
    while big_enough and len(views) < n_views:
        far = max(big_enough, key=lambda s: min(abs(s[0] - f) for f, _ in views))
        views.append(far)
        big_enough.remove(far)
    return sorted(views)


def _span(lo: float, hi: float, least: float, limit: int) -> tuple[int, int]:
    """[lo, hi] widened around its centre to at least `least` px, kept inside 0..limit."""
    if hi - lo < least:
        centre = (lo + hi) / 2
        lo, hi = centre - least / 2, centre + least / 2
        if lo < 0:
            lo, hi = 0.0, min(float(limit), hi - lo)
        if hi > limit:
            lo, hi = max(0.0, lo - (hi - limit)), float(limit)
    return max(0, int(lo)), min(limit, round(hi))


def crop(frame: np.ndarray, box: Box) -> np.ndarray | None:
    """The box with a margin and, for a small one, its surroundings (at least _MIN_CONTEXT of the
    frame), scaled to _CROP_SIDE px on its longest side, with the box outlined so the model
    knows which person or object in the picture is the candidate."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    px, py = (x2 - x1) * _CROP_PAD, (y2 - y1) * _CROP_PAD
    least = _MIN_CONTEXT * min(w, h)
    ix1, ix2 = _span(x1 - px, x2 + px, least, w)
    iy1, iy2 = _span(y1 - py, y2 + py, least, h)
    if ix2 - ix1 < 4 or iy2 - iy1 < 4:
        return None
    view = frame[iy1:iy2, ix1:ix2]
    scale = _CROP_SIDE / max(view.shape[:2])
    size = (max(1, round(view.shape[1] * scale)), max(1, round(view.shape[0] * scale)))
    view = cv2.resize(view, size, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    thick = 2
    cv2.rectangle(
        view,
        (max(0, round((x1 - ix1) * scale) - thick), max(0, round((y1 - iy1) * scale) - thick)),
        (min(size[0] - 1, round((x2 - ix1) * scale) + thick),
         min(size[1] - 1, round((y2 - iy1) * scale) + thick)),
        _OUTLINE,
        thick,
    )  # fmt: skip
    return view


def candidate_image(views: list[np.ndarray]) -> np.ndarray:
    """One candidate's views side by side."""
    height = max(v.shape[0] for v in views)
    width = sum(v.shape[1] for v in views) + _GAP * (len(views) - 1)
    sheet = np.zeros((height, width, 3), np.uint8)
    x = 0
    for view in views:
        sheet[: view.shape[0], x : x + view.shape[1]] = view
        x += view.shape[1] + _GAP
    return sheet


def fits_prompt(question: str, views: int) -> str:
    """Whether one outlined candidate itself fits the trigger or question (ADR 0043).

    The reference asked, for numbered candidates in one call, which match a description. Asking
    which ones the footage "is about" took everyone in the scene (an office where one person
    uses a phone: all nine people), and with a dozen numbered pictures in one call the model
    mixed up the numbers (it took the person next to the one with the phone). One candidate per
    call has nothing to number."""
    moments = f" It shows the same candidate at {views} moments, side by side." if views > 1 else ""
    return (
        "This picture is from a security camera clip. The candidate is the person or object "
        "inside the magenta outline; the rest of the picture is only its surroundings."
        f'{moments} The clip was reported for: "{question}". Does the outlined person or '
        "object itself fit that? A person only if that person is clearly doing it; an object "
        "only if it is the object it is about. Being in the same scene, being near it, or doing "
        "something else does not count. Look closely. Answer only with JSON: "
        '{"fits": true} or {"fits": false}.'
    )


def _truthy(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "yes", "false", "no"):
        return value.strip().lower() in ("true", "yes")
    return None


def parse_fits(text: str) -> bool | None:
    """The answer's verdict: {"fits": true}, or a bare true / false / yes / no; None if it can't
    be read."""
    data = extract_json(text, expect=dict)
    if isinstance(data, dict) and (verdict := _truthy(data.get("fits"))) is not None:
        return verdict
    words = re.findall(r"[a-z]+", text.lower())
    return _truthy(words[0]) if len(words) == 1 else None


_RETRY_NOTE = (
    "Your previous answer could not be read. Answer with exactly one of these and nothing "
    'else: {"fits": true} or {"fits": false}.\n\n'
)


def pick_tracks(
    vlm: VisionLanguageModel,
    question: str,
    candidates: dict[int, list[tuple[int, Box]]],
    frame_of: Callable[[int], np.ndarray | None],
    concurrency: int = 1,
) -> set[int]:
    """The track ids that fit the question, one call per track (`concurrency` at a time).
    `candidates`: track id -> (keyframe, box) sightings; `frame_of(keyframe)` gives that
    keyframe's picture.

    An unreadable answer is asked again once; still unreadable, that track is left out (one odd
    answer never hides the others). A VLM error (unreachable, quota used up, request refused)
    is raised: the marking fails with that reason and is tried again, instead of being stored
    as marks that show nothing."""
    crops: list[tuple[int, list[np.ndarray]]] = []
    for track_id, sightings in candidates.items():
        views = []
        for keyframe, box in pick_views(sightings):
            frame = frame_of(keyframe)
            if frame is not None and (c := crop(frame, box)) is not None:
                views.append(c)
        if views:
            crops.append((track_id, views))
    if not crops:
        return set()
    refused: list[VLMError] = []

    def judge(item: tuple[int, list[np.ndarray]]) -> bool:
        track_id, views = item
        prompt = fits_prompt(question, len(views))
        for attempt in (1, 2):
            if refused:  # another call was refused: the rest would be too
                return False
            try:
                reply = vlm.complete(
                    [candidate_image(views)],
                    prompt if attempt == 1 else _RETRY_NOTE + prompt,
                    max_tokens=PICK_MAX_TOKENS,
                    image_max_side=_CROP_SIDE * PICK_VIEWS,
                )
            except VLMError as error:
                log.warning("picking track %d failed: %s", track_id, error)
                refused.append(error)
                return False
            verdict = parse_fits(reply.text)
            if verdict is not None:
                return verdict
            log.warning("unreadable pick answer for track %d: %r", track_id, reply.text[:200])
        return False

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        verdicts = list(pool.map(judge, crops))
    if refused:
        raise refused[0]
    return {track_id for (track_id, _), fits in zip(crops, verdicts, strict=True) if fits}
