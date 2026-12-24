"""AIST++ 1,408 本のプロダンサー 3D モーション × InfernoSaber 63 次元深層楽曲特徴を用いて、
以下 2 モデルを RTX 5070 Ti GPU 上で学習し models/aist_dance_dit.pt に保存するスクリプト。

1. MusicGenreStyleNet:
   InfernoSaber 63 次元深層音楽特徴 -> 10 ダンスジャンル混合プロファイル分類器
2. DanceFlowDiT (Conditional Rectified Flow Matching + AdaLN-Zero DiT + CFG):
   InfernoSaber 深層特徴 + ダンスジャンル条件 -> 10 次元プロダンサー 3D 軌道生成モデル
   位置・速度・加速度・運動学整合性の複合ロス＋左右ミラー拡張(×2)＋EMA 重みで最高品質に収束させる。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dance_diffusion import DanceFlowDiT, MusicGenreStyleNet, NUM_GENRES


class AistDanceWindowDataset(Dataset):
    """毎エポック、1,408 本のダンスからランダム 64 ステップ窓＋左右ミラー反転拡張を生成。"""

    def __init__(
        self,
        samples: list[dict],
        audio_mean: torch.Tensor,
        audio_std: torch.Tensor,
        window_len: int = 64,
        augment: bool = True,
        samples_per_dance: int = 4,
    ) -> None:
        self.samples = samples
        self.audio_mean = audio_mean.float()
        self.audio_std = audio_std.float()
        self.window_len = window_len
        self.augment = augment
        self.samples_per_dance = samples_per_dance

        # 事前に float32 正規化済みオーディオを RAM 上に展開（約 60MB で爆速ゼロオーバーヘッド！）
        self.audios: list[torch.Tensor] = []
        self.motions: list[torch.Tensor] = []
        self.genres: list[int] = []
        for s in samples:
            a = (s["audio"].float() - self.audio_mean) / self.audio_std
            a = torch.clamp(a, -6.0, 6.0)
            m = s["motion"].float()
            self.audios.append(a)
            self.motions.append(m)
            self.genres.append(int(s["genre_id"]))

    def __len__(self) -> int:
        return len(self.samples) * self.samples_per_dance

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        d_i = idx % len(self.samples)
        a = self.audios[d_i]
        m = self.motions[d_i]
        g = self.genres[d_i]
        L = len(m)
        W = self.window_len

        if L >= W:
            if self.augment:
                st = int(torch.randint(0, L - W + 1, (1,)).item())
            else:
                st = ((idx // len(self.samples)) * max(1, (L - W) // max(1, self.samples_per_dance))) % max(1, L - W + 1)
            a_win = a[st : st + W].clone()
            m_win = m[st : st + W].clone()
        else:
            a_win = torch.zeros((W, a.shape[1]), dtype=torch.float32)
            m_win = torch.zeros((W, m.shape[1]), dtype=torch.float32)
            a_win[:L] = a
            m_win[:L] = m
            # 短い末端は最後フレームでパディング（速度0）
            if L < W:
                a_win[L:] = a[-1]
                m_win[L:] = m[-1]
                m_win[L:, 4:8] = 0.0

        if self.augment:
            # 50% 左右ミラー反転: [rx, ry, lx, ly, vrx, vry, vlx, vly, body_x, head_dy]
            if torch.rand(1).item() < 0.5:
                m_mir = m_win.clone()
                m_mir[:, 0] = -m_win[:, 2]  # rx <- -lx
                m_mir[:, 1] = m_win[:, 3]   # ry <- ly
                m_mir[:, 2] = -m_win[:, 0]  # lx <- -rx
                m_mir[:, 3] = m_win[:, 1]   # ly <- ry
                m_mir[:, 4] = -m_win[:, 6]  # vrx <- -vlx
                m_mir[:, 5] = m_win[:, 7]   # vry <- vly
                m_mir[:, 6] = -m_win[:, 4]  # vlx <- -vrx
                m_mir[:, 7] = m_win[:, 5]   # vly <- vry
                m_mir[:, 8] = -m_win[:, 8]  # body_x <- -body_x
                m_win = m_mir
            # オーディオ特徴へ極小ガウスノイズ（過学習防止）
            a_win = a_win + torch.randn_like(a_win) * 0.02

        return a_win, m_win, g


def _dance_flow_loss(x0_hat: torch.Tensor, x0: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """EDGE / Flow Matching 用の位置 + 速度 + 加速度 + 運動学整合性 複合損失。"""
    # 1. 位置・体幹・頭部の再構成（手の位置 0..3 と body_x/head_dy 8..9 を重視）
    w_ch = torch.tensor([1.4, 1.4, 1.4, 1.4, 0.8, 0.8, 0.8, 0.8, 1.2, 1.2], device=x0.device)
    loss_pos = (F.smooth_l1_loss(x0_hat, x0, reduction="none", beta=0.15) * w_ch).mean()

    # 2. 時間微分（速度一致ロス：手の勢い・キメ・曲線の流れを忠実再現）
    d_hat = x0_hat[:, 1:, :] - x0_hat[:, :-1, :]
    d_gt = x0[:, 1:, :] - x0[:, :-1, :]
    loss_vel = (F.smooth_l1_loss(d_hat, d_gt, reduction="none", beta=0.10) * w_ch).mean()

    # 3. 2 階微分（加速度一致ロス：高周波ブルブル振動を防ぎ、滑らかなプロダンサー曲線にする）
    dd_hat = d_hat[:, 1:, :4] - d_hat[:, :-1, :4]
    dd_gt = d_gt[:, 1:, :4] - d_gt[:, :-1, :4]
    loss_acc = F.smooth_l1_loss(dd_hat, dd_gt, beta=0.10)

    # 4. 両手相対ベクトル (R - L) 一致ロス（クロスオーバーやユニゾンなど両手協調ポーズを鮮明化！）
    rel_hat = x0_hat[:, :, 0:2] - x0_hat[:, :, 2:4]
    rel_gt = x0[:, :, 0:2] - x0[:, :, 2:4]
    loss_rel = F.smooth_l1_loss(rel_hat, rel_gt, beta=0.15)

    total = loss_pos + 1.6 * loss_vel + 0.7 * loss_acc + 0.5 * loss_rel
    return total, {
        "pos": float(loss_pos.item()),
        "vel": float(loss_vel.item()),
        "acc": float(loss_acc.item()),
        "rel": float(loss_rel.item()),
    }


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def main() -> None:
    ap = argparse.ArgumentParser(description="AIST++ × InfernoSaber Music-to-Dance DiT 学習")
    ap.add_argument("--dataset", type=Path, default=Path("ml_data/aist_processed/aist_dance_dataset.pt"))
    ap.add_argument("--out", type=Path, default=Path("models/aist_dance_dit.pt"))
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--genre-epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--window-len", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    print(f"[train] Loading dataset {args.dataset} on {device}...")
    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    samples = data["samples"]
    audio_mean = data["audio_mean"]
    audio_std = data["audio_std"]
    train_s = [s for s in samples if s["split"] == "train"]
    val_s = [s for s in samples if s["split"] == "val"]
    print(f"[train] train_dances={len(train_s)}, val_dances={len(val_s)}, window={args.window_len}")

    train_ds = AistDanceWindowDataset(train_s, audio_mean, audio_std, window_len=args.window_len, augment=True, samples_per_dance=3)
    val_ds = AistDanceWindowDataset(val_s, audio_mean, audio_std, window_len=args.window_len, augment=False, samples_per_dance=2)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # =========================================================================
    # Stage A: MusicGenreStyleNet (InfernoSaber 63d -> AIST++ 10 ダンスジャンル)
    # =========================================================================
    genre_net = MusicGenreStyleNet(audio_dim=data["audio_feat_dim"]).to(device)
    opt_g = torch.optim.AdamW(genre_net.parameters(), lr=1e-3, weight_decay=2e-2)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.genre_epochs)
    best_g_state = copy.deepcopy(genre_net.state_dict())
    best_g_loss = float("inf")

    t0 = time.perf_counter()
    for ep in range(1, args.genre_epochs + 1):
        genre_net.train()
        tr_loss = 0.0
        for a_win, _, g_id in train_loader:
            a_win = a_win.to(device, non_blocking=True)
            g_id = g_id.to(device, non_blocking=True)
            logits = genre_net(a_win)
            loss = F.cross_entropy(logits, g_id, label_smoothing=0.10)
            opt_g.zero_grad(set_to_none=True)
            loss.backward()
            opt_g.step()
            tr_loss += float(loss.item())
        sched_g.step()

        genre_net.eval()
        va_loss, va_ok, va_n = 0.0, 0, 0
        with torch.inference_mode():
            for a_win, _, g_id in val_loader:
                a_win = a_win.to(device, non_blocking=True)
                g_id = g_id.to(device, non_blocking=True)
                logits = genre_net(a_win)
                va_loss += float(F.cross_entropy(logits, g_id).item()) * len(g_id)
                va_ok += int((logits.argmax(dim=-1) == g_id).sum().item())
                va_n += len(g_id)
        va_loss /= max(1, va_n)
        va_acc = va_ok / max(1, va_n)
        if va_loss < best_g_loss:
            best_g_loss = va_loss
            best_g_state = copy.deepcopy(genre_net.state_dict())
        if ep in (1, 10, 20, args.genre_epochs):
            print(f"[genre] ep {ep:2d}/{args.genre_epochs} | tr={tr_loss / len(train_loader):.3f} val={va_loss:.3f} val_acc={va_acc * 100:.1f}%")
    genre_net.load_state_dict(best_g_state)
    print(f"[genre] Done in {time.perf_counter() - t0:.1f}s (best val_loss={best_g_loss:.3f})")

    # =========================================================================
    # Stage B: DanceFlowDiT (Conditional Rectified Flow Matching Transformer)
    # =========================================================================
    model = DanceFlowDiT(
        audio_dim=data["audio_feat_dim"],
        motion_dim=data["motion_dim"],
        num_genres=NUM_GENRES,
        d_model=args.d_model,
        nhead=8,
        num_layers=args.layers,
        dropout=0.10,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[dit] DanceFlowDiT params={n_params / 1e6:.2f}M | starting {args.epochs} epochs on {device}...")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val = float("inf")
    best_ema_state = copy.deepcopy(ema_model.state_dict())
    t1 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_sum = 0.0
        for a_win, m_win, g_id in train_loader:
            a_win = a_win.to(device, non_blocking=True)
            x0 = m_win.to(device, non_blocking=True)
            g_oh = F.one_hot(g_id.to(device, non_blocking=True), num_classes=NUM_GENRES).float()

            B = x0.shape[0]
            # Logit-normal / uniform 混合タイムステップサンプリング（中盤〜クリーン近傍を重点学習！）
            t = torch.sigmoid(torch.randn(B, device=device) * 0.9)
            t = torch.clamp(t, 0.005, 0.995)
            eps = torch.randn_like(x0)
            x_t = (1.0 - t[:, None, None]) * x0 + t[:, None, None] * eps
            # 15% CFG 条件ドロップ
            drop_mask = torch.rand(B, device=device) < 0.15

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                x0_hat = model(x_t, t, a_win, g_oh, cond_drop_mask=drop_mask)
                loss, _ = _dance_flow_loss(x0_hat.float(), x0.float())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            _update_ema(ema_model, model, decay=0.992 if ep > 5 else 0.95)
            tr_sum += float(loss.item())
        sched.step()

        # Validation（固定乱数シードで EMA モデルを安定評価）
        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            ema_model.eval()
            va_sum, va_pos, va_vel, n_b = 0.0, 0.0, 0.0, 0
            g_rng = torch.Generator(device=device).manual_seed(1234)
            with torch.inference_mode():
                for a_win, m_win, g_id in val_loader:
                    a_win = a_win.to(device, non_blocking=True)
                    x0 = m_win.to(device, non_blocking=True)
                    g_oh = F.one_hot(g_id.to(device, non_blocking=True), num_classes=NUM_GENRES).float()
                    B = x0.shape[0]
                    t = torch.rand(B, device=device, generator=g_rng) * 0.95 + 0.025
                    eps = torch.randn(x0.shape, device=device, generator=g_rng)
                    x_t = (1.0 - t[:, None, None]) * x0 + t[:, None, None] * eps
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        x0_hat = ema_model(x_t, t, a_win, g_oh)
                    loss, comps = _dance_flow_loss(x0_hat.float(), x0.float())
                    va_sum += float(loss.item())
                    va_pos += comps["pos"]
                    va_vel += comps["vel"]
                    n_b += 1
            va_avg = va_sum / max(1, n_b)
            if va_avg < best_val:
                best_val = va_avg
                best_ema_state = copy.deepcopy(ema_model.state_dict())
            el = time.perf_counter() - t1
            print(
                f"[dit] ep {ep:3d}/{args.epochs} | tr={tr_sum / len(train_loader):.4f} "
                f"val={va_avg:.4f} (pos={va_pos / n_b:.4f} vel={va_vel / n_b:.4f}) "
                f"best={best_val:.4f} | {el:.1f}s"
            )

    # 保存
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "config": {
            "audio_dim": data["audio_feat_dim"],
            "motion_dim": data["motion_dim"],
            "num_genres": NUM_GENRES,
            "genres": list(data["genres"]),
            "d_model": args.d_model,
            "layers": args.layers,
            "window_len": args.window_len,
        },
        "audio_mean": audio_mean,
        "audio_std": audio_std,
        "scales": data["scales"],
        "genre_net": genre_net.state_dict(),
        "dit_ema": best_ema_state,
        "best_val_loss": best_val,
    }
    torch.save(ckpt, args.out)
    print(f"[train] SAVED checkpoint -> {args.out} ({args.out.stat().st_size / (1024 * 1024):.1f} MB) | best_val={best_val:.4f}")


if __name__ == "__main__":
    main()
