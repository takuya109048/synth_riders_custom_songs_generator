"""Music-to-Dance Conditional Flow Matching Diffusion Transformer (DiT / EDGE方式) &
InfernoSaber 63次元深層楽曲特徴 -> AIST++ 10ダンスジャンル自動推定器。

1. MusicGenreStyleNet:
   InfernoSaber 63 次元深層特徴量から、AIST++ 10 ジャンル
   (Break / Pop / Lock / MiddleHipHop / LAHipHop / House / Waack / Krump / StreetJazz / BalletJazz)
   のソフト混合確率を予測し、任意の新曲・セクションの曲調に最適なプロダンス語彙を引き出す。

2. DanceFlowDiT (x0-prediction Rectified Flow Matching + AdaLN-Zero DiT + CFG):
   - 入力: ノイズ混入プロダンス軌道 x_t [B, L, 10], 時刻 t in [0,1],
           InfernoSaber 63次元音楽特徴 [B, L, 63], ダンスジャンル混合重み [B, 10]
   - 出力: クリーンなプロダンサー 10 次元 VR 軌道 x0_hat [B, L, 10]
           [rx, ry, lx, ly, vrx, vry, vlx, vly, body_x, head_dy]
   - 推論: 24 ステップ Flow ODE + Classifier-Free Guidance (CFG) + 16 ステップ境界 Inpainting により、
           何分の曲でも繋ぎ目ゼロ・平均顔崩壊ゼロで独創的なプロダンス軌道を生成する。
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from inferno_audio import AUDIO_FEAT_DIM
from prepare_aist_dataset import AIST_GENRES, MOTION_DIM

NUM_GENRES = len(AIST_GENRES)  # 10


class SinusoidalPosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TimestepEmbedder(nn.Module):
    def __init__(self, d_model: int, freq_dim: int = 128) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class MusicGenreStyleNet(nn.Module):
    """InfernoSaber 63 次元深層特徴量窓 [B, L, 63] から 10 ダンスジャンル確率分布を推定する。"""

    def __init__(self, audio_dim: int = AUDIO_FEAT_DIM, d_model: int = 128, num_genres: int = NUM_GENRES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(audio_dim, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=4, dilation=4),
            nn.GELU(),
        )
        self.attn_w = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(0.20),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_genres),
        )

    def forward(self, audio_blc: torch.Tensor) -> torch.Tensor:
        h = self.net(audio_blc.transpose(1, 2)).transpose(1, 2)  # [B, L, D]
        w = torch.softmax(self.attn_w(h), dim=1)
        pooled_attn = (h * w).sum(dim=1)
        pooled_std = h.std(dim=1)
        return self.head(torch.cat([pooled_attn, pooled_std], dim=-1))


class _AdaLNDiTBlock(nn.Module):
    """AdaLN-Zero Conditioning を備えた DiT Transformer Block。"""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.ada_mlp = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada_mlp[-1].weight)
        nn.init.zeros_(self.ada_mlp[-1].bias)

    def forward(self, x: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_mlp(cond_vec).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out
        h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.ffn(h2)
        return x


class DanceFlowDiT(nn.Module):
    """x0-prediction Conditional Rectified Flow Matching DiT for 3D Pro-Dance Generation."""

    def __init__(
        self,
        audio_dim: int = AUDIO_FEAT_DIM,
        motion_dim: int = MOTION_DIM,
        num_genres: int = NUM_GENRES,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.audio_dim = audio_dim
        self.motion_dim = motion_dim
        self.d_model = d_model

        # 双方向音楽エンコーダ（局所リズム + フレーズ構造）
        self.audio_enc = nn.Sequential(
            nn.Linear(audio_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.audio_conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.audio_conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2)
        self.audio_conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=4, dilation=4)
        self.audio_norm = nn.LayerNorm(d_model)

        self.motion_in = nn.Linear(motion_dim, d_model)
        self.fuse_in = nn.Linear(d_model * 2, d_model)
        self.pos_enc = SinusoidalPosEnc(d_model, max_len=512)

        self.t_embed = TimestepEmbedder(d_model)
        self.genre_embed = nn.Sequential(
            nn.Linear(num_genres, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.blocks = nn.ModuleList([_AdaLNDiTBlock(d_model, nhead, dropout=dropout) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        self.out_head = nn.Linear(d_model, motion_dim)

    def forward(
        self,
        x_t: torch.Tensor,  # [B, L, 10]
        t: torch.Tensor,  # [B] in [0, 1] (0=clean, 1=noise)
        audio_feats: torch.Tensor,  # [B, L, 63]
        genre_probs: torch.Tensor,  # [B, 10] (soft mix or one-hot, zero for uncond)
        cond_drop_mask: torch.Tensor | None = None,  # [B] True -> drop condition (CFG)
    ) -> torch.Tensor:
        if cond_drop_mask is not None:
            keep = (~cond_drop_mask).to(audio_feats.dtype)
            audio_feats = audio_feats * keep[:, None, None]
            genre_probs = genre_probs * keep[:, None]

        # 音楽コンテキスト符号化
        a = self.audio_enc(audio_feats)
        at = a.transpose(1, 2)
        at = at + F.gelu(self.audio_conv1(at))
        at = at + F.gelu(self.audio_conv2(at))
        at = at + F.gelu(self.audio_conv3(at))
        a = self.audio_norm(at.transpose(1, 2))

        # モーション入力＋音楽をステップ単位で融合
        m = self.motion_in(x_t)
        h = self.pos_enc(self.fuse_in(torch.cat([m, a], dim=-1)))

        cond_vec = self.t_embed(t) + self.genre_embed(genre_probs)
        for blk in self.blocks:
            h = blk(h, cond_vec)

        shift, scale = self.final_ada(cond_vec).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.out_head(h)

    @torch.inference_mode()
    def sample_window(
        self,
        audio_feats: torch.Tensor,  # [B, L, 63]
        genre_probs: torch.Tensor,  # [B, 10]
        *,
        steps: int = 28,
        cfg_scale: float = 2.4,
        prefix_x0: torch.Tensor | None = None,  # [B, P, 10] 境界 Inpainting 用
        noise_init: torch.Tensor | None = None,  # [B, L, 10] サビ反復モチーフ共有ノイズ用
    ) -> torch.Tensor:
        """Rectified Flow ODE 積分 (t: 1 -> 0) + CFG + プレフィックス Inpainting でダンス窓を生成。"""
        B, L, _ = audio_feats.shape
        device = audio_feats.device
        x = noise_init.clone().to(device) if noise_init is not None else torch.randn((B, L, self.motion_dim), device=device)

        ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
        z_audio = torch.zeros_like(audio_feats)
        z_genre = torch.zeros_like(genre_probs)
        prefix_len = int(prefix_x0.shape[1]) if prefix_x0 is not None else 0
        # 初期ノイズ noise_init 由来のプレフィックスノイズをそのまま使い、実行ごとの乱数ブレを完全排除 (100%決定論!)
        eps_fix = x[:, :prefix_len].clone() if prefix_len > 0 else None

        for i in range(steps):
            t_cur = ts[i]
            t_next = ts[i + 1]
            t_vec = torch.full((B,), float(t_cur.item()), device=device)

            # Inpainting: 既知プレフィックスを現在時刻 t_cur の線形補間へソフト拘束
            if prefix_x0 is not None and eps_fix is not None:
                x_known = (1.0 - t_cur) * prefix_x0 + t_cur * eps_fix
                x[:, :prefix_len] = x_known

            if cfg_scale != 1.0:
                x_in = torch.cat([x, x], dim=0)
                t_in = torch.cat([t_vec, t_vec], dim=0)
                a_in = torch.cat([audio_feats, z_audio], dim=0)
                g_in = torch.cat([genre_probs, z_genre], dim=0)
                x0_both = self.forward(x_in, t_in, a_in, g_in)
                x0_c, x0_u = x0_both.chunk(2, dim=0)
                x0_hat = x0_u + cfg_scale * (x0_c - x0_u)
            else:
                x0_hat = self.forward(x, t_vec, audio_feats, genre_probs)

            x0_hat = torch.clamp(x0_hat, -1.35, 1.35)
            # Rectified Flow の厳密速度場 v = (x_t - x_0) / max(t, eps) で Euler 積分
            denom = max(float(t_cur.item()), 1e-3)
            vel = (x - x0_hat) / denom
            dt = float((t_cur - t_next).item())
            x = x - vel * dt

        if prefix_x0 is not None:
            # 境界を滑らかにクロスフェード（先頭 8 ステップは確定、次の 8 ステップで滑らかブレンド）
            half = max(1, prefix_len // 2)
            x[:, :half] = prefix_x0[:, :half]
            if prefix_len > half:
                w = torch.linspace(1.0, 0.0, prefix_len - half, device=device)[None, :, None]
                x[:, half:prefix_len] = w * prefix_x0[:, half:prefix_len] + (1.0 - w) * x[:, half:prefix_len]
        return torch.clamp(x, -1.25, 1.25)

    @torch.inference_mode()
    def generate_full_song(
        self,
        audio_feats_norm: np.ndarray,  # [T, 63] 正規化済み
        genre_probs_per_win: np.ndarray,  # [n_wins, 10]
        *,
        window_len: int = 64,
        overlap: int = 16,
        steps: int = 28,
        cfg_scale: float = 2.4,
        seed: int = 42,
        motif_similarity: np.ndarray | None = None,  # [n_wins, n_wins] 音楽自己類似行列（サビ反復共有ノイズ用）
    ) -> np.ndarray:
        """任意の長さの曲全体 [T, 10] を境界 Inpainting ＋ 音楽的サビ反復モチーフ共有で一気通貫生成する。"""
        device = next(self.parameters()).device
        T = len(audio_feats_norm)
        stride = window_len - overlap
        starts = list(range(0, max(1, T - window_len + 1), stride))
        if starts[-1] + window_len < T:
            starts.append(max(0, T - window_len))

        rng = np.random.default_rng(seed)
        # 各窓の初期ノイズを生成。音楽的に酷似した過去窓（1番サビ→2番サビ等）があればノイズを 55% 共有してテーマ統一＆発展！
        win_noises: list[np.ndarray] = []
        for wi in range(len(starts)):
            base_z = rng.standard_normal((window_len, self.motion_dim)).astype(np.float32)
            if motif_similarity is not None and wi >= 2:
                prev_sims = motif_similarity[wi, : wi - 1]
                best_j = int(np.argmax(prev_sims))
                if float(prev_sims[best_j]) >= 0.86:
                    # 55% 同じ初期ノイズ + 45% 新規ノイズ（分散=1保存）→ 共通ダンスモチーフを継承しつつ新鮮な変化！
                    alpha = 0.55
                    beta = math.sqrt(1.0 - alpha * alpha)
                    base_z = alpha * win_noises[best_j] + beta * base_z
            win_noises.append(base_z)

        out = np.zeros((T, self.motion_dim), dtype=np.float32)
        filled_to = 0

        for wi, st in enumerate(starts):
            en = min(T, st + window_len)
            seg_len = en - st
            a_win = np.zeros((window_len, self.audio_dim), dtype=np.float32)
            a_win[:seg_len] = audio_feats_norm[st:en]
            a_t = torch.from_numpy(a_win[None]).to(device)
            g_idx = min(wi, len(genre_probs_per_win) - 1)
            g_t = torch.from_numpy(genre_probs_per_win[g_idx][None].astype(np.float32)).to(device)
            z_t = torch.from_numpy(win_noises[wi][None]).to(device)

            prefix_t = None
            if wi > 0 and filled_to > st:
                ov = min(overlap, filled_to - st)
                if ov >= 4:
                    prefix_t = torch.from_numpy(out[st : st + ov][None]).to(device)

            gen = self.sample_window(a_t, g_t, steps=steps, cfg_scale=cfg_scale, prefix_x0=prefix_t, noise_init=z_t)[0].cpu().numpy()

            if wi == 0 or filled_to <= st:
                out[st:en] = gen[:seg_len]
            else:
                ov = min(overlap, filled_to - st, seg_len)
                w = np.linspace(1.0, 0.0, ov, dtype=np.float32)[:, None]
                out[st : st + ov] = w * out[st : st + ov] + (1.0 - w) * gen[:ov]
                if seg_len > ov:
                    out[st + ov : en] = gen[ov:seg_len]
            filled_to = max(filled_to, en)

        return out
