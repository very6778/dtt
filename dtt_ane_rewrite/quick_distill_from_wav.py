#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from dtt_ane_rewrite.distill_dtt_core import (
    add_dtt_repo_to_syspath,
    build_teacher,
    maybe_init_student_shared,
    patch_stft_compat,
)
from dtt_ane_rewrite.dtt_ane_core import DTTNetANECore


def load_audio_stereo(path: Path) -> np.ndarray:
    wav, _ = sf.read(str(path), always_2d=True)
    wav = wav.astype(np.float32)  # [T, C]
    wav = wav.T                   # [C, T]
    if wav.shape[0] == 1:
        wav = np.repeat(wav, 2, axis=0)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    return wav


def pick_chunk(wav: np.ndarray, chunk_size: int, rng: random.Random) -> np.ndarray:
    n = wav.shape[1]
    if n < chunk_size:
        pad = np.zeros((2, chunk_size - n), dtype=np.float32)
        return np.concatenate([wav, pad], axis=1)
    start = rng.randint(0, n - chunk_size)
    return wav[:, start : start + chunk_size]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path("dttnet_pytorch_repo"))
    ap.add_argument("--model-name", type=str, default="vocals", choices=["vocals", "bass", "drums", "other"])
    ap.add_argument("--teacher-ckpt", type=Path, required=True)
    ap.add_argument("--wav", type=Path, required=True)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--freeze-bn", action="store_true", help="Use eval-mode BatchNorm during quick distill.")
    ap.add_argument("--start-ckpt", type=Path, default=Path("dtt_ane_rewrite/runs/current_ane_core/student_last.pt"))
    ap.add_argument("--init-shared", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("dtt_ane_rewrite/runs/quick_distill_wav"))
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    patch_stft_compat()
    add_dtt_repo_to_syspath(args.repo_root)

    device = torch.device(args.device)
    teacher = build_teacher(args.repo_root, args.model_name, args.teacher_ckpt, device=device).eval()
    student = DTTNetANECore().to(device=device)

    if args.start_ckpt is not None and args.start_ckpt.exists():
        obj = torch.load(str(args.start_ckpt), map_location="cpu")
        state = obj["student_state_dict"] if isinstance(obj, dict) and "student_state_dict" in obj else obj
        student.load_state_dict(state, strict=False)
    elif args.init_shared:
        maybe_init_student_shared(student, teacher)

    wav = load_audio_stereo(args.wav)
    chunk_size = int(teacher.chunk_size)
    rng = random.Random(args.seed + wav.shape[1])

    student.train()
    teacher.eval()
    if args.freeze_bn:
        for m in student.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr)

    rows = []
    for step in range(1, args.steps + 1):
        losses = []
        for _ in range(args.batch_size):
            chunk = pick_chunk(wav, chunk_size=chunk_size, rng=rng)
            mix = torch.from_numpy(chunk).unsqueeze(0).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                x_spec = teacher.stft(mix)
                t_spec = teacher(x_spec)
            y_spec = student(x_spec)
            # SmoothL1 is less explosive than plain L1 for this quick calibration loop.
            losses.append(F.smooth_l1_loss(y_spec, t_spec))

        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=args.clip_grad)
        opt.step()

        rows.append({"step": step, "loss": float(loss.detach().cpu().item())})
        if step % 20 == 0 or step == 1 or step == args.steps:
            print(json.dumps(rows[-1]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "quick_wav",
        "model_name": args.model_name,
        "device": str(device),
        "teacher_ckpt": str(args.teacher_ckpt),
        "wav": str(args.wav),
        "steps": args.steps,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "clip_grad": args.clip_grad,
        "freeze_bn": bool(args.freeze_bn),
        "loss_last": rows[-1]["loss"] if rows else None,
        "loss_mean": float(np.mean([r["loss"] for r in rows])) if rows else None,
    }
    torch.save({"student_state_dict": student.state_dict(), "summary": summary}, args.out_dir / "student_last.pt")
    (args.out_dir / "train_stats.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Saved: {args.out_dir / 'student_last.pt'}")
    print(f"Saved: {args.out_dir / 'train_stats.json'}")


if __name__ == "__main__":
    main()
