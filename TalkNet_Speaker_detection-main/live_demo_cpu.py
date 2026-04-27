"""
live_demo_cpu.py  –  CPU-only Active Speaker Detection (no GPU / no TalkNet)
=============================================================================
Drop-in replacement for live_demo.py when running on a machine without a GPU
or the TalkNet model. Uses:
  - Haar Cascade face detection (OpenCV, fast on CPU)
  - Lightweight optical-flow + mouth-region motion scorer instead of TalkNet
  - All original overlays, HUD, score bars, and logging preserved

Usage (live camera):
    python live_demo_cpu.py

Usage (video file):
    python live_demo_cpu.py --video myvideo.mp4

Usage (evaluation log):
    python live_demo_cpu.py --video myvideo.mp4 --log results/run.csv

Press Q to quit.
"""

import argparse
import collections
import csv
import os
import sys
import time

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
SPEAKER_COLORS = {0: (0, 210, 0), 1: (0, 140, 255), 2: (255, 60, 120)}


# ──────────────────────────────────────────────────────────────────────────────
# Args
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera",    type=int,   default=0)
    parser.add_argument("--video",     default=None,
                        help="Use a video file instead of live camera")
    parser.add_argument("--max-faces", type=int,   default=2)
    parser.add_argument("--min-score", type=float, default=0.28,
                        help="Minimum fused score to label as SPEAKING")
    parser.add_argument("--log",       default=None,
                        help="Path to CSV log for evaluation export")
    parser.add_argument("--no-audio",  action="store_true")
    parser.add_argument("--list-mics", action="store_true")
    parser.add_argument("--mic",       type=int,   default=None)
    parser.add_argument("--whisper",   default="tiny")
    parser.add_argument("--chunk",     type=float, default=1.5)
    parser.add_argument("--threads",   type=int,   default=None)
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Face cascade (works with any opencv-python installation)
# ──────────────────────────────────────────────────────────────────────────────

def get_face_cascade():
    cascade_path = None
    if hasattr(cv2, "data"):
        candidate = os.path.join(cv2.data.haarcascades,
                                 "haarcascade_frontalface_default.xml")
        if os.path.isfile(candidate):
            cascade_path = candidate

    if cascade_path is None:
        cv2_root   = os.path.dirname(cv2.__file__)
        candidates = [
            os.path.join(cv2_root, "data",
                         "haarcascade_frontalface_default.xml"),
            os.path.join(cv2_root, "../share/opencv4/haarcascades",
                         "haarcascade_frontalface_default.xml"),
            os.path.join(cv2_root, "../opencv/data/haarcascades",
                         "haarcascade_frontalface_default.xml"),
        ]
        for c in candidates:
            c = os.path.normpath(c)
            if os.path.isfile(c):
                cascade_path = c
                break

    # Also accept a copy in the home directory
    if cascade_path is None:
        home_c = os.path.expanduser("~/haarcascade_frontalface_default.xml")
        if os.path.isfile(home_c):
            cascade_path = home_c

    if cascade_path is None:
        raise FileNotFoundError(
            "Cannot find haarcascade_frontalface_default.xml.\n"
            "Install opencv-python or place the XML in your home directory."
        )
    return cv2.CascadeClassifier(cascade_path)


# ──────────────────────────────────────────────────────────────────────────────
# Face detection
# ──────────────────────────────────────────────────────────────────────────────

def detect_faces(frame, cascade, max_faces):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dets = cascade.detectMultiScale(gray, scaleFactor=1.1,
                                    minNeighbors=5, minSize=(60, 60))
    boxes = []
    if len(dets) > 0:
        # Sort by area descending — largest detections are most likely real faces
        for (x, y, w, h) in sorted(dets, key=lambda d: d[2]*d[3], reverse=True)[:max_faces]:
            boxes.append((x, y, x + w, y + h))
    return boxes


def crop_face_with_padding(frame, x1, y1, x2, y2, padding=0.25):
    h, w   = frame.shape[:2]
    pad_w  = int((x2 - x1) * padding)
    pad_h  = int((y2 - y1) * padding)
    return frame[max(0, y1-pad_h):min(h, y2+pad_h),
                 max(0, x1-pad_w):min(w, x2+pad_w)]


# ──────────────────────────────────────────────────────────────────────────────
# Lightweight visual scorer (NO GPU / NO TalkNet needed)
# ──────────────────────────────────────────────────────────────────────────────

class LightweightVisualScorer:
    def __init__(self):
        self._prev:       dict = {}   # face_id -> previous gray crop (float32)
        self._prev_edges: dict = {}   # face_id -> previous Sobel edge map
        self._history:    dict = {}   # face_id -> deque of raw scores

    def update(self, face_id: int, face_bgr) -> float:
        if face_bgr is None or face_bgr.size == 0:
            return 0.0

        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64)).astype(np.float32) / 255.0

        if face_id not in self._history:
            self._history[face_id] = collections.deque(maxlen=6)
            self._prev[face_id]    = gray
            self._prev_edges[face_id] = np.zeros((29, 64), np.float32)
            return 0.0

        prev = self._prev[face_id]
        h    = gray.shape[0]

        # Mouth region: bottom 45% (rows 35-64 in a 64px crop)
        mouth_y   = int(h * 0.55)
        mouth_now = gray[mouth_y:, :]
        mouth_pre = prev[mouth_y:, :]

        # Signal 1: raw pixel motion
        diff_score = float(np.clip(np.abs(mouth_now - mouth_pre).mean() * 20.0, 0.0, 1.0))

        # Signal 2: Sobel edge-diff — detects lip shape change even with subtle motion
        uint8 = (mouth_now * 255).astype(np.uint8)
        sx = cv2.Sobel(uint8, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(uint8, cv2.CV_32F, 0, 1, ksize=3)
        edges_now  = np.sqrt(sx * sx + sy * sy) / 1024.0
        edge_diff  = float(np.clip(
            np.abs(edges_now - self._prev_edges[face_id]).mean() * 12.0, 0.0, 1.0))
        self._prev_edges[face_id] = edges_now

        # Signal 3: texture variance (open-mouth proxy)
        mu        = mouth_now.mean()
        var_score = float(np.clip(np.mean((mouth_now - mu) ** 2) * 28.0, 0.0, 1.0))

        raw = 0.35 * diff_score + 0.45 * edge_diff + 0.20 * var_score
        self._prev[face_id] = gray
        self._history[face_id].append(raw)
        return float(np.mean(self._history[face_id]))


# ──────────────────────────────────────────────────────────────────────────────
# Face tracker (unchanged from original)
# ──────────────────────────────────────────────────────────────────────────────

class FaceTracker:
    # Confirmed faces live for 180 frames (~6 s) without a detection before expiring.
    # After expiry their last position is remembered as a "ghost" for 300 more frames
    # so that a returning person gets their original ID back.
    def __init__(self, max_faces=2, distance_threshold=0.30,
                 confirm_frames=4,
                 expire_unconfirmed=20, expire_confirmed=180,
                 ghost_frames=300, ghost_radius=0.30):
        self.max_faces           = max_faces
        self.distance_threshold  = distance_threshold
        self.confirm_frames      = confirm_frames
        self.expire_unconfirmed  = expire_unconfirmed
        self.expire_confirmed    = expire_confirmed
        self.ghost_frames        = ghost_frames
        self.ghost_radius        = ghost_radius
        self._tracked_faces: dict = {}
        self._age:           dict = {}
        self._last_seen:     dict = {}
        self._ghost:         dict = {}   # fid -> (centroid, ghost_until_frame)
        self._next_id             = 0
        self._frame_idx           = 0

    def update(self, face_centroids):
        self._frame_idx += 1

        # Expire active tracks
        stale = []
        for fid, last in self._last_seen.items():
            limit = self.expire_confirmed if self._age.get(fid, 0) >= self.confirm_frames \
                    else self.expire_unconfirmed
            if self._frame_idx - last > limit:
                stale.append(fid)
        for fid in stale:
            if self._age.get(fid, 0) >= self.confirm_frames:
                # Park confirmed faces as ghosts so they can be resurrected
                self._ghost[fid] = (self._tracked_faces[fid],
                                    self._frame_idx + self.ghost_frames)
            self._tracked_faces.pop(fid, None)
            self._age.pop(fid, None)
            self._last_seen.pop(fid, None)

        # Expire old ghosts
        dead_ghosts = [fid for fid, (_, until) in self._ghost.items()
                       if self._frame_idx > until]
        for fid in dead_ghosts:
            del self._ghost[fid]

        if not face_centroids:
            return []

        assigned, used = [], set()
        for c in face_centroids[:self.max_faces]:
            # 1. Try to match an active track
            best_id, best_d = None, float("inf")
            for fid, kc in self._tracked_faces.items():
                if fid in used:
                    continue
                d = np.hypot(c[0] - kc[0], c[1] - kc[1])
                if d < best_d:
                    best_d, best_id = d, fid

            if best_id is not None and best_d < self.distance_threshold:
                self._tracked_faces[best_id] = c
                self._age[best_id]           = self._age.get(best_id, 0) + 1
                self._last_seen[best_id]     = self._frame_idx
                used.add(best_id)
                assigned.append(best_id)
                continue

            # 2. Try to resurrect a ghost (person came back after a pause)
            ghost_id, ghost_d = None, float("inf")
            for fid, (gc, _) in self._ghost.items():
                d = np.hypot(c[0] - gc[0], c[1] - gc[1])
                if d < ghost_d:
                    ghost_d, ghost_id = d, fid

            if ghost_id is not None and ghost_d < self.ghost_radius:
                del self._ghost[ghost_id]
                self._tracked_faces[ghost_id] = c
                self._age[ghost_id]           = self.confirm_frames  # already confirmed
                self._last_seen[ghost_id]     = self._frame_idx
                used.add(ghost_id)
                assigned.append(ghost_id)
                continue

            # 3. New face
            fid = self._next_id
            self._tracked_faces[fid] = c
            self._age[fid]           = 1
            self._last_seen[fid]     = self._frame_idx
            used.add(fid)
            assigned.append(fid)
            self._next_id += 1

        return assigned

    def is_confirmed(self, fid):
        return self._age.get(fid, 0) >= self.confirm_frames

    def get_confirmed_fids(self):
        """All currently tracked face IDs that have passed confirmation."""
        return [fid for fid in self._tracked_faces if self.is_confirmed(fid)]


# ──────────────────────────────────────────────────────────────────────────────
# Audio VAD (optional, graceful fallback if unavailable)
# ──────────────────────────────────────────────────────────────────────────────

def try_start_vad(mic_device=None):
    try:
        from audio_modules import VoiceActivityDetector
        vad = VoiceActivityDetector(mic_device=mic_device)
        vad.start()
        print("[VAD] Started.")
        return vad
    except Exception as e:
        print(f"[VAD] Unavailable ({e}). Audio weight set to 0.5.")
        return None


def try_start_whisper(model_size, chunk, mic_device=None):
    try:
        from audio_modules import WhisperTranscriber
        tr = WhisperTranscriber(model_size, chunk, mic_device)
        tr.start()
        return tr
    except Exception as e:
        print(f"[Whisper] Unavailable ({e}).")
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Fusion (same logic as original AudioVisualFusion, inlined to avoid import)
# ──────────────────────────────────────────────────────────────────────────────

class CPUFusion:
    def __init__(self, base_visual=0.70, smoothing=10):
        self.base_visual = base_visual
        self._buffers: dict  = {}
        self._latest:  dict  = {}

    def fuse(self, face_id, visual_score, audio_vad):
        # Higher visual weight because our scorer is visual-only on CPU
        if audio_vad > 0.75 or audio_vad < 0.25:
            alpha = max(0.0, self.base_visual - 0.15)
        else:
            alpha = min(1.0, self.base_visual + 0.10)

        raw = alpha * visual_score + (1.0 - alpha) * audio_vad
        if face_id not in self._buffers:
            self._buffers[face_id] = collections.deque(maxlen=10)
        self._buffers[face_id].append(raw)
        score = float(np.mean(self._buffers[face_id]))
        self._latest[face_id] = score
        return score

    def get_active_speaker(self, face_ids, visual_scores, audio_vad, min_score):
        if not face_ids:
            return None
        # Only one confirmed face and mic is clearly active → must be them
        if len(face_ids) == 1 and audio_vad >= 0.75:
            self.fuse(face_ids[0], visual_scores.get(face_ids[0], 0.5), audio_vad)
            return face_ids[0]
        fused = {fid: self.fuse(fid, visual_scores.get(fid, 0.0), audio_vad)
                 for fid in face_ids}
        best = max(fused, key=fused.__getitem__)
        return best if fused[best] >= min_score else None

    def get_fused_score(self, face_id):
        return self._latest.get(face_id, 0.0)


# ──────────────────────────────────────────────────────────────────────────────
# Drawing (identical to original)
# ──────────────────────────────────────────────────────────────────────────────

def draw_speaker_box(frame, x1, y1, x2, y2, color, label, fused_score, is_speaking):
    if is_speaking:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cl = max(12, (x2 - x1) // 6)
        for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            cv2.line(frame, (cx, cy), (cx + dx*cl, cy), color, 4)
            cv2.line(frame, (cx, cy), (cx, cy + dy*cl), color, 4)
        tag = f"{label}  SPEAKING"
        (tw, th), _ = cv2.getTextSize(tag, FONT, 0.62, 1)
        cv2.rectangle(frame, (x1, y1-th-14), (x1+tw+10, y1), color, -1)
        cv2.putText(frame, tag, (x1+5, y1-6), FONT, 0.62, (0,0,0), 2, cv2.LINE_AA)
    else:
        dc = tuple(int(c * 0.4) for c in color)
        cv2.rectangle(frame, (x1, y1), (x2, y2), dc, 1)
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.50, 1)
        cv2.rectangle(frame, (x1, y1-th-8), (x1+tw+6, y1), dc, -1)
        cv2.putText(frame, label, (x1+3, y1-4), FONT, 0.50, (180,180,180), 1, cv2.LINE_AA)


def draw_score_bars(frame, x, y, visual_score, audio_vad, fused_score, frame_height):
    if y + 56 >= frame_height:
        return
    for lbl, val, color in [("vis", visual_score, (200,150,255)),
                              ("aud", audio_vad,    (100,220,190)),
                              ("fus", fused_score,  (255,220,80))]:
        cv2.rectangle(frame, (x, y), (x+80, y+9), (50,50,50), -1)
        cv2.rectangle(frame, (x, y), (x+int(80*val), y+9), color, -1)
        cv2.putText(frame, f"{lbl}:{val:.2f}", (x, y-2), FONT, 0.36, (190,190,190), 1, cv2.LINE_AA)
        y += 15


def draw_caption_bar(frame, transcript, speaker_id=None):
    if not transcript:
        return
    h, w   = frame.shape[:2]
    prefix = f"Speaker {speaker_id + 1}: " if speaker_id is not None else ""
    full   = prefix + transcript
    txt    = ("… " + full[-88:]) if len(full) > 88 else full
    color  = SPEAKER_COLORS.get(speaker_id % 3, (180, 180, 180)) \
             if speaker_id is not None else (180, 180, 180)
    ov = frame.copy()
    cv2.rectangle(ov, (0, h-52), (w, h), (8, 8, 8), -1)
    cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (0, h-52), (7, h), color, -1)
    cv2.putText(frame, txt, (14, h-16), FONT, 0.62, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hud(frame, fps, frame_ms, num_faces, vad_prob, scorer_name="CPU"):
    info = (f"FPS:{fps:.1f}  {frame_ms:.0f}ms  faces:{num_faces}"
            f"  vad:{vad_prob:.2f}  [{scorer_name}]")
    cv2.putText(frame, info, (8, 24), FONT, 0.44, (160,160,160), 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
# Performance logger (identical to original)
# ──────────────────────────────────────────────────────────────────────────────

class PerformanceLogger:
    def __init__(self, log_path):
        self.log_path = log_path
        self._records = []

    def log(self, frame_idx, fps, frame_ms, vad_prob, num_faces, active_speaker_id):
        self._records.append({
            "frame":          frame_idx,
            "fps":            round(fps,        1),
            "ms":             round(frame_ms,   2),
            "vad":            round(vad_prob,   3),
            "faces":          num_faces,
            "active_speaker": active_speaker_id,
        })

    def save(self):
        if not self._records:
            return
        from pathlib import Path
        Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._records[0].keys())
            writer.writeheader()
            writer.writerows(self._records)
        print(f"[Perf] {len(self._records)} frames logged → {self.log_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if args.list_mics:
        import sounddevice as sd
        print(sd.query_devices())
        sys.exit(0)

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)

    face_cascade  = get_face_cascade()
    face_tracker  = FaceTracker(max_faces=args.max_faces)
    visual_scorer = LightweightVisualScorer()
    fusion        = CPUFusion()
    perf_logger   = PerformanceLogger(args.log) if args.log else None

    # Optional audio
    vad = None
    if not args.no_audio:
        vad = try_start_vad(args.mic)

    transcriber = None
    if not args.no_audio:
        transcriber = try_start_whisper(args.whisper, args.chunk, args.mic)

    # Open source: file or camera
    source = args.video if args.video else args.camera
    cap    = cv2.VideoCapture(source)
    if not cap.isOpened():
        label = args.video if args.video else f"camera {args.camera}"
        print(f"[Error] Cannot open {label}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS,          30)

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[Source] {source}  {fw}x{fh}  Q to quit")
    print("[Mode]   CPU-only  (LightweightVisualScorer, no TalkNet)")

    prev_time           = time.perf_counter()
    fps_history         = collections.deque(maxlen=30)
    last_speaking_frame: dict = {}
    persist_frames      = 20
    frame_idx           = 0
    caption_text        = ""
    caption_speaker_id  = None
    last_caption_seq    = -1
    last_active_speaker = None   # last non-None active speaker, for captions
    last_face_box:  dict = {}    # fid -> most recent bounding box (for coasting)
    last_vis_score: dict = {}    # fid -> most recent visual score (for coasting)

    try:
        while True:
            t0         = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            face_boxes = detect_faces(frame, face_cascade, args.max_faces)
            centroids  = [
                ((x1+x2)/2/fw, (y1+y2)/2/fh)
                for x1, y1, x2, y2 in face_boxes
            ]
            face_ids  = face_tracker.update(centroids)
            audio_vad = vad.get_speech_probability() if vad else 0.5

            # Update visual scores and box cache only for currently detected confirmed faces
            for box, fid in zip(face_boxes, face_ids):
                if not face_tracker.is_confirmed(fid):
                    continue
                last_face_box[fid] = box
                x1, y1, x2, y2 = box
                crop = crop_face_with_padding(frame, x1, y1, x2, y2)
                if crop.size > 0:
                    last_vis_score[fid] = visual_scorer.update(fid, crop)

            # Fusion runs on ALL confirmed tracked faces (including ones Haar missed this frame)
            all_confirmed  = face_tracker.get_confirmed_fids()
            active_speaker = fusion.get_active_speaker(
                all_confirmed,
                {fid: last_vis_score.get(fid, 0.0) for fid in all_confirmed},
                audio_vad, args.min_score)

            if active_speaker is not None:
                last_speaking_frame[active_speaker] = frame_idx
                last_active_speaker = active_speaker

            # Draw every confirmed face at its last known box (coasting over missed frames)
            for fid in all_confirmed:
                if fid not in last_face_box:
                    continue
                x1, y1, x2, y2 = last_face_box[fid]
                fused_score  = fusion.get_fused_score(fid)
                frames_since = frame_idx - last_speaking_frame.get(fid, -9999)
                is_speaking  = (fid == active_speaker) or (frames_since <= persist_frames)
                color        = SPEAKER_COLORS.get(fid % 3, SPEAKER_COLORS[0])
                draw_speaker_box(frame, x1, y1, x2, y2, color,
                                 f"Speaker {fid+1}", fused_score, is_speaking)
                draw_score_bars(frame, x1, y2+4,
                                last_vis_score.get(fid, 0.0),
                                audio_vad, fused_score, fh)

            if transcriber:
                txt, seq = transcriber.get_latest_with_seq()
                if seq != last_caption_seq and txt:
                    last_caption_seq   = seq
                    caption_text       = txt
                    caption_speaker_id = last_active_speaker
            draw_caption_bar(frame, caption_text, caption_speaker_id)

            now = time.perf_counter()
            fps_history.append(1.0 / max(now - prev_time, 1e-6))
            prev_time = now
            fps       = float(np.mean(fps_history))
            frame_ms  = (now - t0) * 1000
            draw_hud(frame, fps, frame_ms, len(face_boxes), audio_vad)

            if perf_logger:
                perf_logger.log(frame_idx, fps, frame_ms, audio_vad,
                                len(face_boxes), active_speaker)

            cv2.imshow("Active Speaker Detection [CPU]", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_idx += 1

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if vad:
            vad.stop()
        if transcriber:
            transcriber.stop()
        if perf_logger:
            perf_logger.save()


if __name__ == "__main__":
    main()
