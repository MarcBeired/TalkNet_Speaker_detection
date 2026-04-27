"""
evaluate.py — Evaluate a live_demo_cpu.py performance log.

Usage:
    python evaluate.py results/live_run.c
    python evaluate.py results/live_run.csv          # any filename works
"""

import csv
import math
import os
import sys
from datetime import datetime


def load_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        raise ValueError("CSV is empty.")
    return rows


def run(log_path):
    rows = load_csv(log_path)

    vad   = [float(r["vad"])   for r in rows]
    ms    = [float(r["ms"])    for r in rows]
    fps   = [float(r["fps"])   for r in rows]
    faces = [int(r["faces"])   for r in rows]
    spk   = [r["active_speaker"].strip() for r in rows]

    y_true = [1 if v > 0.5 else 0 for v in vad]
    y_pred = [0 if s in ("", "-1") else 1 for s in spk]

    TP = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    FP = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    FN = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    TN = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    P   = TP / max(TP + FP, 1)
    R   = TP / max(TP + FN, 1)
    F1  = 2 * P * R / max(P + R, 1e-9)
    Acc = (TP + TN) / len(rows)

    ms_s     = sorted(ms)
    n        = len(ms_s)
    mean_ms  = sum(ms) / n
    p50      = ms_s[int(n * 0.50)]
    p90      = ms_s[int(n * 0.90)]
    p99      = ms_s[int(n * 0.99)]
    mean_fps = sum(fps) / len(fps)

    switches  = sum(1 for i in range(1, len(spk)) if spk[i] != spk[i - 1])
    stability = 1.0 - switches / len(rows)
    sp_vad    = [vad[i] for i, s in enumerate(spk) if s not in ("", "-1")]
    si_vad    = [vad[i] for i, s in enumerate(spk) if s in ("", "-1")]
    vad_sp    = sum(sp_vad) / max(len(sp_vad), 1)
    vad_si    = sum(si_vad) / max(len(si_vad), 1)
    face_rate = sum(1 for f in faces if f > 0) / len(faces)

    lines = [
        f"Evaluation Report",
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Log file  : {os.path.abspath(log_path)}",
        f"",
        f"=== Classification (VAD > 0.5 used as ground truth) ===",
        f"Frames total             : {len(rows)}",
        f"Precision                : {P:.4f}",
        f"Recall                   : {R:.4f}",
        f"F1                       : {F1:.4f}",
        f"Accuracy                 : {Acc:.4f}",
        f"TP={TP}  FP={FP}  FN={FN}  TN={TN}",
        f"",
        f"=== Latency & Throughput ===",
        f"Mean FPS                 : {mean_fps:.1f}",
        f"Mean frame latency       : {mean_ms:.1f} ms",
        f"p50 latency              : {p50:.1f} ms",
        f"p90 latency              : {p90:.1f} ms",
        f"p99 latency              : {p99:.1f} ms",
        f"",
        f"=== System Consistency ===",
        f"Prediction stability     : {stability:.4f}  (1.0 = never flickers)",
        f"VAD when SPEAKING        : {vad_sp:.4f}  (want high)",
        f"VAD when SILENT          : {vad_si:.4f}  (want low)",
        f"Speaking frame ratio     : {sum(y_pred)/len(y_pred):.4f}",
        f"Face detection rate      : {face_rate:.4f}",
        f"Avg faces per frame      : {sum(faces)/len(faces):.2f}",
    ]

    report = "\n".join(lines)

    # Save alongside the log file
    out_path = os.path.splitext(log_path)[0] + "_eval.txt"
    with open(out_path, "w") as f:
        f.write(report + "\n")

    print(report)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluate.py <log_file>")
        sys.exit(1)
    run(sys.argv[1])
