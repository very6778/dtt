#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import torch
import torch.nn.functional as F

from dtt_ane_rewrite.dtt_ane_core import DTTNetANECore


def patch_stft_compat() -> None:
    """
    DTT original code calls torch.stft without return_complex.
    Keep compatibility on modern torch.
    """

    _orig = torch.stft

    def _stft(*args, **kwargs):
        kwargs.setdefault("return_complex", False)
        return _orig(*args, **kwargs)

    torch.stft = _stft  # type: ignore[assignment]


def add_dtt_repo_to_syspath(repo_root: Path) -> None:
    import sys

    p = str(repo_root.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


def dtt_model_cfg(name: str) -> dict:
    name = name.lower()
    if name in ("vocals", "drums", "other"):
        dim_f = 2048
        bn = 8
    elif name == "bass":
        dim_f = 864
        bn = 2
    else:
        raise ValueError(f"Unsupported target/model name: {name}")

    return dict(
        target_name=name,
        lr=1e-4,
        optimizer="adamW",
        dim_f=dim_f,
        dim_t=256,
        n_fft=6144,
        hop_length=1024,
        overlap=3072,
        audio_ch=2,
        block_type="TFC_TDF_Res2",
        num_blocks=5,
        l=3,
        g=32,
        k=3,
        bn=bn,
        bias=False,
        bn_norm="BN",
        bandsequence=dict(rnn_type="LSTM", bidirectional=True, num_layers=4, n_heads=2),
    )


def build_teacher(repo_root: Path, model_name: str, ckpt_path: Optional[Path], device: torch.device):
    patch_stft_compat()
    add_dtt_repo_to_syspath(repo_root)
    from src.dp_tdf.dp_tdf_net import DPTDFNet  # type: ignore

    teacher = DPTDFNet(**dtt_model_cfg(model_name)).to(device).eval()
    if ckpt_path is not None:
        obj = torch.load(str(ckpt_path), map_location="cpu")
        state = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
        missing, unexpected = teacher.load_state_dict(state, strict=False)
        print(
            json.dumps(
                {
                    "teacher_ckpt": str(ckpt_path),
                    "missing_keys": len(missing),
                    "unexpected_keys": len(unexpected),
                }
            )
        )
    return teacher


def maybe_init_student_shared(student: DTTNetANECore, teacher) -> None:
    # Shared endpoints are shape-compatible.
    with torch.no_grad():
        student.first_conv[0].weight.copy_(teacher.first_conv[0].weight)
        student.final_conv.weight.copy_(teacher.final_conv[0].weight)
        if teacher.final_conv[0].bias is not None and student.final_conv.bias is not None:
            student.final_conv.bias.copy_(teacher.final_conv[0].bias)


@dataclass
class TrainStat:
    step: int
    loss_total: float
    loss_distill: float
    loss_supervised: float


def train_synthetic(
    teacher,
    student,
    device: torch.device,
    steps: int,
    batch_size: int,
    freq_bins: int,
    frames: int,
    lr: float,
    distill_w: float,
    sup_w: float,
) -> list[TrainStat]:
    opt = torch.optim.AdamW(student.parameters(), lr=lr)
    stats: list[TrainStat] = []
    student.train()
    teacher.eval()

    for step in range(1, steps + 1):
        x = torch.randn((batch_size, 4, freq_bins, frames), device=device)
        with torch.no_grad():
            t = teacher(x)
        y = student(x)

        loss_distill = F.l1_loss(y, t)
        # Synthetic mode has no ground truth target spec; keep hook for uniformity.
        loss_supervised = torch.zeros([], device=device)
        loss = distill_w * loss_distill + sup_w * loss_supervised

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        opt.step()

        stats.append(
            TrainStat(
                step=step,
                loss_total=float(loss.detach().cpu().item()),
                loss_distill=float(loss_distill.detach().cpu().item()),
                loss_supervised=float(loss_supervised.detach().cpu().item()),
            )
        )
    return stats


def iter_musdb_batches(
    repo_root: Path,
    data_dir: Path,
    model_name: str,
    batch_size: int,
    num_workers: int,
    epoch_size: int,
):
    add_dtt_repo_to_syspath(repo_root)
    from src.datamodules.musdb_datamodule import MusdbDataModule  # type: ignore

    # Keep same defaults as repo's active musdb18_hq config to avoid split mismatch assertions.
    validation_set = [
        "Actions - One Minute Smile",
        "Clara Berry And Wooldog - Waltz For My Victims",
        "Johnny Lokke - Promises & Lies",
        "Patrick Talbot - A Reason To Leave",
        "Triviul - Angelsaint",
    ]

    cfg = dtt_model_cfg(model_name)
    dm = MusdbDataModule(
        data_dir=str(data_dir),
        aug_params=[2, 20],
        target_name=cfg["target_name"],
        overlap=cfg["overlap"],
        hop_length=cfg["hop_length"],
        dim_t=cfg["dim_t"],
        sample_rate=44100,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=False,
        external_datasets=None,
        audio_ch=2,
        epoch_size=epoch_size,
        validation_set=validation_set,
    )
    dm.setup(stage="fit")
    return dm.train_dataloader()


def train_musdb(
    teacher,
    student,
    repo_root: Path,
    data_dir: Path,
    model_name: str,
    device: torch.device,
    train_batches: int,
    batch_size: int,
    num_workers: int,
    epoch_size: int,
    lr: float,
    distill_w: float,
    sup_w: float,
) -> list[TrainStat]:
    opt = torch.optim.AdamW(student.parameters(), lr=lr)
    stats: list[TrainStat] = []
    student.train()
    teacher.eval()

    dl = iter_musdb_batches(repo_root, data_dir, model_name, batch_size, num_workers, epoch_size)
    step = 0
    for mix_wave, target_wave in dl:
        step += 1
        if step > train_batches:
            break
        mix_wave = mix_wave.to(device=device, dtype=torch.float32)
        target_wave = target_wave.to(device=device, dtype=torch.float32)

        with torch.no_grad():
            x_spec = teacher.stft(mix_wave)
            t_spec = teacher(x_spec)
            gt_spec = teacher.stft(target_wave)

        y_spec = student(x_spec)

        loss_distill = F.l1_loss(y_spec, t_spec)
        loss_supervised = F.l1_loss(y_spec, gt_spec)
        loss = distill_w * loss_distill + sup_w * loss_supervised

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        opt.step()

        stats.append(
            TrainStat(
                step=step,
                loss_total=float(loss.detach().cpu().item()),
                loss_distill=float(loss_distill.detach().cpu().item()),
                loss_supervised=float(loss_supervised.detach().cpu().item()),
            )
        )
    return stats


def summarize(stats: Iterable[TrainStat]) -> dict:
    rows = list(stats)
    if not rows:
        return {"steps": 0}
    return {
        "steps": len(rows),
        "loss_total_last": rows[-1].loss_total,
        "loss_total_mean": float(sum(x.loss_total for x in rows) / len(rows)),
        "loss_distill_last": rows[-1].loss_distill,
        "loss_distill_mean": float(sum(x.loss_distill for x in rows) / len(rows)),
        "loss_supervised_last": rows[-1].loss_supervised,
        "loss_supervised_mean": float(sum(x.loss_supervised for x in rows) / len(rows)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path("dttnet_pytorch_repo"))
    ap.add_argument("--model-name", type=str, default="vocals", choices=["vocals", "bass", "drums", "other"])
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--mode", type=str, default="synthetic", choices=["synthetic", "musdb"])
    ap.add_argument("--data-dir", type=Path, default=None, help="Required when mode=musdb")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--distill-w", type=float, default=1.0)
    ap.add_argument("--sup-w", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=30, help="Synthetic mode total steps")
    ap.add_argument("--train-batches", type=int, default=30, help="Musdb mode max train batches")
    ap.add_argument("--epoch-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--init-shared", action="store_true")
    ap.add_argument("--freq-bins", type=int, default=2048)
    ap.add_argument("--frames", type=int, default=256)
    ap.add_argument("--out-dir", type=Path, default=Path("dtt_ane_rewrite/runs/distill_v1"))
    args = ap.parse_args()

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    teacher = build_teacher(args.repo_root, args.model_name, args.teacher_ckpt, device=device)
    student = DTTNetANECore().to(device)
    if args.init_shared:
        maybe_init_student_shared(student, teacher)

    if args.mode == "synthetic":
        stats = train_synthetic(
            teacher=teacher,
            student=student,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            freq_bins=args.freq_bins,
            frames=args.frames,
            lr=args.lr,
            distill_w=args.distill_w,
            sup_w=args.sup_w,
        )
    else:
        if args.data_dir is None:
            raise ValueError("--data-dir is required in musdb mode")
        stats = train_musdb(
            teacher=teacher,
            student=student,
            repo_root=args.repo_root,
            data_dir=args.data_dir,
            model_name=args.model_name,
            device=device,
            train_batches=args.train_batches,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            epoch_size=args.epoch_size,
            lr=args.lr,
            distill_w=args.distill_w,
            sup_w=args.sup_w,
        )

    summary = {
        "mode": args.mode,
        "model_name": args.model_name,
        "device": str(device),
        "teacher_ckpt": str(args.teacher_ckpt) if args.teacher_ckpt else None,
        "train": summarize(stats),
        "hparams": {
            "batch_size": args.batch_size,
            "lr": args.lr,
            "distill_w": args.distill_w,
            "sup_w": args.sup_w,
            "steps": args.steps,
            "train_batches": args.train_batches,
            "init_shared": args.init_shared,
        },
    }

    torch.save({"student_state_dict": student.state_dict(), "summary": summary}, args.out_dir / "student_last.pt")
    (args.out_dir / "train_stats.json").write_text(
        json.dumps(
            {"summary": summary, "rows": [s.__dict__ for s in stats]},
            indent=2,
        )
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved: {args.out_dir / 'student_last.pt'}")
    print(f"Saved: {args.out_dir / 'train_stats.json'}")


if __name__ == "__main__":
    main()
