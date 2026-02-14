#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from dtt_ane_rewrite.distill_dtt_core import (
    add_dtt_repo_to_syspath,
    build_teacher,
    patch_stft_compat,
)
from dtt_ane_rewrite.dtt_ane_core import DTTNetANECore


def istft_compat(model, x: torch.Tensor) -> torch.Tensor:
    dim_b = x.shape[0]
    x = torch.cat([x, model.freq_pad.repeat([x.shape[0], 1, 1, x.shape[-1]])], -2)
    x = x.reshape([dim_b, model.audio_ch, 2, model.n_bins, -1]).reshape([dim_b * model.audio_ch, 2, model.n_bins, -1])
    x = x.permute([0, 2, 3, 1]).contiguous()
    x = torch.view_as_complex(x)
    x = torch.istft(x, n_fft=model.n_fft, hop_length=model.hop_length, window=model.window, center=True)
    return x.reshape([dim_b, model.audio_ch, -1])


def snr_db(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> float:
    p = (ref * ref).mean()
    e = ((ref - est) ** 2).mean()
    return float((10.0 * torch.log10((p + eps) / (e + eps))).item())


def load_stereo_chunk(path: Path, chunk: int, seed: int) -> np.ndarray:
    wav, sr = sf.read(str(path), always_2d=True)
    wav = wav.astype(np.float32)
    # [T, C] -> [C, T]
    wav = wav.T
    if wav.shape[0] == 1:
        wav = np.repeat(wav, 2, axis=0)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    n = wav.shape[1]
    if n < chunk:
        pad = np.zeros((2, chunk - n), dtype=np.float32)
        return np.concatenate([wav, pad], axis=1)
    rng = random.Random(seed + n)
    start = rng.randint(0, n - chunk)
    return wav[:, start : start + chunk]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path("dttnet_pytorch_repo"))
    ap.add_argument("--model-name", choices=["vocals", "bass", "drums", "other"], default="vocals")
    ap.add_argument("--teacher-ckpt", type=Path, required=True)
    ap.add_argument("--student-ckpt", type=Path, required=True)
    ap.add_argument("--wav", type=Path, required=True)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("dtt_ane_rewrite/mini_eval_teacher_gap.json"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    patch_stft_compat()
    add_dtt_repo_to_syspath(args.repo_root)

    device = torch.device(args.device)
    teacher = build_teacher(args.repo_root, args.model_name, args.teacher_ckpt, device=device).eval()
    student = DTTNetANECore().to(device).eval()

    obj = torch.load(str(args.student_ckpt), map_location="cpu")
    state = obj["student_state_dict"] if isinstance(obj, dict) and "student_state_dict" in obj else obj
    student.load_state_dict(state, strict=False)

    rows = []
    with torch.no_grad():
        for i in range(args.chunks):
            wav_np = load_stereo_chunk(args.wav, teacher.chunk_size, seed=args.seed + i)
            mix = torch.from_numpy(wav_np).unsqueeze(0).to(device)

            x_spec = teacher.stft(mix)
            t_spec = teacher(x_spec)
            s_spec = student(x_spec)
            t_wav = istft_compat(teacher, t_spec)
            s_wav = istft_compat(teacher, s_spec)

            rows.append(
                {
                    "idx": i,
                    "spec_mae": float((s_spec - t_spec).abs().mean().item()),
                    "spec_snr_db": snr_db(s_spec, t_spec),
                    "wave_mae": float((s_wav - t_wav).abs().mean().item()),
                    "wave_snr_db": snr_db(s_wav, t_wav),
                }
            )

    summary = {
        "chunks": len(rows),
        "spec_mae_mean": float(np.mean([r["spec_mae"] for r in rows])),
        "spec_snr_mean_db": float(np.mean([r["spec_snr_db"] for r in rows])),
        "wave_mae_mean": float(np.mean([r["wave_mae"] for r in rows])),
        "wave_snr_mean_db": float(np.mean([r["wave_snr_db"] for r in rows])),
    }

    out = {
        "meta": {
            "model_name": args.model_name,
            "teacher_ckpt": str(args.teacher_ckpt),
            "student_ckpt": str(args.student_ckpt),
            "wav": str(args.wav),
            "device": str(device),
            "note": "Teacher output is reference. This is fast mini-gap eval, not MUSDB full benchmark.",
        },
        "summary": summary,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
