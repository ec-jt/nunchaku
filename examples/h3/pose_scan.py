"""Detect native50 and free-running SMD8 hands on the previous curated clips."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import mediapipe as mp

IDS = (0, 2, 4, 5, 6, 8, 9, 10)


def scan(path, hand):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        assert bgr.shape == (768, 1344, 3)
        out = hand.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        row = []
        for p, c in zip(out.multi_hand_landmarks or [], out.multi_handedness or []):
            label = c.classification[0]
            row.append(
                dict(
                    label=label.label,
                    score=label.score,
                    xy=[[round(x.x * 1344, 2), round(x.y * 768, 2)] for x in p.landmark],
                )
            )
        frames.append(row)
    cap.release()
    assert len(frames) == 124
    return dict(mp4=hashlib.sha256(path.read_bytes()).hexdigest(), frames=frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    a = parser.parse_args().root / "artifacts"
    d = a / "pose-qat"
    cv2.setNumThreads(1)
    with mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=0.38
    ) as hand:
        for j, i in enumerate(IDS):
            src = a / f"motion-aligned/baseline/pipeline-{j}"
            assert json.loads(src.with_suffix(".json").read_text())["seed"] == 6100 + i
            (t,) = (a / "hand-detail/teacher-review/media").glob(f"teacher-{i}-*.mp4")
            pair = dict(index=i, version=mp.__version__)
            for name, video in [("student", src.with_suffix(".mp4")), ("teacher", t)]:
                pair[name] = scan(video, hand)
                print(i, name, sum(map(bool, pair[name]["frames"])), flush=True)
            (d / f"landmarks-{i}.json").write_text(json.dumps(pair))


if __name__ == "__main__":
    main()
