"""InfernoSaber v2_expert 学習済み深層モデル（Audio Encoder / Intensity ResTCN / Timing ResTCN）の
PyTorch (CUDA) 完全一致ローダ＆ 16 分拍同期・深層楽曲特徴量抽出器。

- Hugging Face (BierHerr/InfernoSaber revision=v2_expert) の学習済み重み:
    - models/infernosaber_v2/encoder/encoder.h5   (68,576 params: [N, 24, 20, 1] -> [N, 16])
    - models/infernosaber_v2/intensity/best.keras (60,481 params: 1Hz 82ch -> 全曲強度シェア曲線)
    - models/infernosaber_v2/timing/best.keras    (180,483 params: 100Hz 86ch -> 0/1/2 打点確率分布)
    - models/infernosaber_v2/normalization.json   (82ch 学習時統計量)
- TensorFlow 不要で h5py からそのまま PyTorch へ厳密ロードし、RTX 5070 Ti GPU 上で高速推論する。
"""

from __future__ import annotations

import io
import json
import math
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import h5py
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import signal

# InfernoSaber 固定契約定数
INFERNO_SR_BEAT = 16000
INFERNO_FFT = 512
INFERNO_HOP = 160
INFERNO_MELS = 80
INFERNO_FEATURES = 82
INFERNO_TIMING_CORE = 512
INFERNO_TIMING_HALO = 254
INFERNO_TIMING_WINDOW = INFERNO_TIMING_CORE + 2 * INFERNO_TIMING_HALO  # 1020

INFERNO_SR_ENC = 14800
INFERNO_ENC_PATCH = 29600  # 2.0 sec

DEFAULT_BUNDLE_DIR = Path(__file__).resolve().parent.parent / "models" / "infernosaber_v2"

# 16分拍同期リッチ特徴の次元数
AUDIO_FEAT_DIM = 63


def _find_ffmpeg() -> str | None:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    winget_root = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
    if winget_root.exists():
        for cand in winget_root.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"):
            return str(cand)
    return None


def decode_mono_waveforms(audio_source: str | Path | bytes) -> tuple[np.ndarray, np.ndarray]:
    """音声ファイルまたはバイト列(OGG/MP3/WAV)から (wav_16k, wav_14800) float32 モノラル波形を高速デコード。"""
    y: np.ndarray
    sr: int
    loaded = False

    if isinstance(audio_source, (bytes, bytearray)):
        try:
            y, sr = sf.read(io.BytesIO(audio_source), dtype="float32", always_2d=False)
            loaded = True
        except Exception:
            loaded = False
        if not loaded:
            with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tf:
                tf.write(audio_source)
                tmp_path = Path(tf.name)
            try:
                y, sr = _decode_path_via_ffmpeg_or_librosa(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)
    else:
        p = Path(audio_source)
        try:
            y, sr = sf.read(str(p), dtype="float32", always_2d=False)
            loaded = True
        except Exception:
            loaded = False
        if not loaded:
            y, sr = _decode_path_via_ffmpeg_or_librosa(p)

    if y.ndim == 2:
        y = y.mean(axis=1, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if len(y) == 0:
        raise ValueError("Empty audio waveform")

    wav_16k = _resample_fast(y, sr, INFERNO_SR_BEAT)
    wav_14800 = _resample_fast(y, sr, INFERNO_SR_ENC)
    return wav_16k, wav_14800


def _decode_path_via_ffmpeg_or_librosa(path: Path) -> tuple[np.ndarray, int]:
    ff = _find_ffmpeg()
    if ff:
        cmd = [
            ff,
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            "32000",
            "-f",
            "f32le",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode == 0 and len(proc.stdout) >= 4:
            return np.frombuffer(proc.stdout, dtype=np.float32).copy(), 32000
    y, sr = librosa.load(str(path), sr=32000, mono=True)
    return np.asarray(y, dtype=np.float32), int(sr)


def _resample_fast(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return y.astype(np.float32, copy=False)
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return signal.resample_poly(y, up, down).astype(np.float32)


# =============================================================================
# 1. InfernoSaber 学習済みモデルの PyTorch 完全再現実装
# =============================================================================


class InfernoAudioEncoder(nn.Module):
    """InfernoSaber encoder.h5 ([N, 24, 20, 1] -> [N, 16]) の厳密 PyTorch 再現。"""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 16, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(480, 128)
        self.fc2 = nn.Linear(128, 16)

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        # 入力は Keras 互換 NHWC [B, 24, 20, 1]
        x = x_nhwc.permute(0, 3, 1, 2).contiguous()
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, kernel_size=2, stride=2)  # 24x20 -> 12x10
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=2, stride=2)  # 12x10 -> 6x5
        # Keras Flatten('channels_last') と同一順序にするため NHWC へ戻してから平坦化
        x = x.permute(0, 2, 3, 1).contiguous().view(x.shape[0], -1)  # 6*5*16 = 480
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x

    @classmethod
    def from_h5(cls, h5_path: Path, device: torch.device) -> "InfernoAudioEncoder":
        m = cls()
        with h5py.File(h5_path, "r") as f:
            mw = f["model_weights"]
            w1 = mw["conv2d/conv2d/kernel:0"][:]  # (3, 3, 1, 32)
            b1 = mw["conv2d/conv2d/bias:0"][:]
            w2 = mw["conv2d_1/conv2d_1/kernel:0"][:]  # (3, 3, 32, 16)
            b2 = mw["conv2d_1/conv2d_1/bias:0"][:]
            wf1 = mw["dense/dense/kernel:0"][:]  # (480, 128)
            bf1 = mw["dense/dense/bias:0"][:]
            wf2 = mw["dense_1/dense_1/kernel:0"][:]  # (128, 16)
            bf2 = mw["dense_1/dense_1/bias:0"][:]
        with torch.no_grad():
            m.conv1.weight.copy_(torch.from_numpy(w1.transpose(3, 2, 0, 1)))
            m.conv1.bias.copy_(torch.from_numpy(b1))
            m.conv2.weight.copy_(torch.from_numpy(w2.transpose(3, 2, 0, 1)))
            m.conv2.bias.copy_(torch.from_numpy(b2))
            m.fc1.weight.copy_(torch.from_numpy(wf1.T))
            m.fc1.bias.copy_(torch.from_numpy(bf1))
            m.fc2.weight.copy_(torch.from_numpy(wf2.T))
            m.fc2.bias.copy_(torch.from_numpy(bf2))
        return m.to(device).eval()


class _ResTCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.conv0 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.ln0 = nn.LayerNorm(channels, eps=1e-3)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.ln1 = nn.LayerNorm(channels, eps=1e-3)

    def forward(self, x: torch.Tensor, mask_b1t: torch.Tensor) -> torch.Tensor:
        res = x
        h = self.conv0(x)
        h = F.relu(self.ln0(h.transpose(1, 2)).transpose(1, 2)) * mask_b1t
        h = self.conv1(h)
        h = F.relu(self.ln1(h.transpose(1, 2)).transpose(1, 2)) * mask_b1t
        return (res + h) * mask_b1t


def _load_keras_tcn_weights(
    keras_zip: Path,
    proj: nn.Conv1d,
    blocks: nn.ModuleList,
    head: nn.Conv1d,
) -> None:
    with zipfile.ZipFile(keras_zip, "r") as z:
        buf = io.BytesIO(z.read("model.weights.h5"))
    with h5py.File(buf, "r") as f:
        layers = f["layers"]

        def _conv(idx: int) -> tuple[np.ndarray, np.ndarray]:
            key = "conv1d" if idx == 0 else f"conv1d_{idx}"
            w = layers[f"{key}/vars/0"][:]  # (K, in_c, out_c)
            b = layers[f"{key}/vars/1"][:]
            return w.transpose(2, 1, 0), b

        def _ln(idx: int) -> tuple[np.ndarray, np.ndarray]:
            key = "layer_normalization" if idx == 0 else f"layer_normalization_{idx}"
            gamma = layers[f"{key}/vars/0"][:]
            beta = layers[f"{key}/vars/1"][:]
            return gamma, beta

        with torch.no_grad():
            wp, bp = _conv(0)
            proj.weight.copy_(torch.from_numpy(wp))
            proj.bias.copy_(torch.from_numpy(bp))

            c_i = 1
            l_i = 0
            for blk in blocks:
                w0, b0 = _conv(c_i)
                g0, be0 = _ln(l_i)
                blk.conv0.weight.copy_(torch.from_numpy(w0))
                blk.conv0.bias.copy_(torch.from_numpy(b0))
                blk.ln0.weight.copy_(torch.from_numpy(g0))
                blk.ln0.bias.copy_(torch.from_numpy(be0))
                c_i += 1
                l_i += 1

                w1, b1 = _conv(c_i)
                g1, be1 = _ln(l_i)
                blk.conv1.weight.copy_(torch.from_numpy(w1))
                blk.conv1.bias.copy_(torch.from_numpy(b1))
                blk.ln1.weight.copy_(torch.from_numpy(g1))
                blk.ln1.bias.copy_(torch.from_numpy(be1))
                c_i += 1
                l_i += 1

            wh, bh = _conv(c_i)
            head.weight.copy_(torch.from_numpy(wh))
            head.bias.copy_(torch.from_numpy(bh))


class InfernoIntensityTCN(nn.Module):
    """InfernoSaber intensity/best.keras ([B, S, 82] -> [B, S] shares) の厳密 PyTorch 再現。"""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv1d(INFERNO_FEATURES, 48, kernel_size=1)
        self.blocks = nn.ModuleList([_ResTCNBlock(48, d) for d in (1, 2, 4, 8)])
        self.head = nn.Conv1d(48, 1, kernel_size=1)

    def forward(self, audio_btc: torch.Tensor, durations_bt: torch.Tensor, mask_bt: torch.Tensor) -> torch.Tensor:
        mask_f = mask_bt.to(audio_btc.dtype)
        mask_b1t = mask_f.unsqueeze(1)
        x = audio_btc.transpose(1, 2) * mask_b1t
        x = self.proj(x) * mask_b1t
        for blk in self.blocks:
            x = blk(x, mask_b1t)
        logits = self.head(x).squeeze(1)  # [B, S]
        scores = logits + torch.log(torch.clamp(durations_bt, min=1e-7))
        scores = torch.where(mask_bt, scores, torch.full_like(scores, -1e9))
        mass = torch.exp(scores - scores.max(dim=1, keepdim=True).values) * mask_f
        return mass / torch.clamp(mass.sum(dim=1, keepdim=True), min=1e-12)

    @classmethod
    def from_keras(cls, keras_path: Path, device: torch.device) -> "InfernoIntensityTCN":
        m = cls()
        _load_keras_tcn_weights(keras_path, m.proj, m.blocks, m.head)
        return m.to(device).eval()


class InfernoTimingTCN(nn.Module):
    """InfernoSaber timing/best.keras ([B, 1020, 82] + [B, 1020, 4] -> [B, 512, 3]) の厳密 PyTorch 再現。"""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv1d(INFERNO_FEATURES + 4, 64, kernel_size=1)
        self.blocks = nn.ModuleList([_ResTCNBlock(64, d) for d in (1, 2, 4, 8, 16, 32, 64)])
        self.head = nn.Conv1d(64, 3, kernel_size=1)

    def forward(self, audio_btc: torch.Tensor, cond_bt4: torch.Tensor, mask_bt: torch.Tensor) -> torch.Tensor:
        x = torch.cat([audio_btc, cond_bt4], dim=-1).transpose(1, 2)
        mask_b1t = mask_bt.to(x.dtype).unsqueeze(1)
        x = x * mask_b1t
        x = self.proj(x) * mask_b1t
        for blk in self.blocks:
            x = blk(x, mask_b1t)
        core = x[:, :, INFERNO_TIMING_HALO : x.shape[2] - INFERNO_TIMING_HALO]
        logits = self.head(core).transpose(1, 2)  # [B, 512, 3]
        return F.softmax(logits, dim=-1)

    @classmethod
    def from_keras(cls, keras_path: Path, device: torch.device) -> "InfernoTimingTCN":
        m = cls()
        _load_keras_tcn_weights(keras_path, m.proj, m.blocks, m.head)
        return m.to(device).eval()


# =============================================================================
# 2. 統合深層楽曲解析エンジン (InfernoSaberExtractor)
# =============================================================================


class InfernoSaberExtractor:
    """InfernoSaber の 3 学習済みモデルを GPU に常駐させ、任意音源から深層特徴量を高速抽出する。"""

    def __init__(self, bundle_dir: Path = DEFAULT_BUNDLE_DIR, device: str | None = None) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        norm = json.loads((self.bundle_dir / "normalization.json").read_text(encoding="utf-8"))
        self.fine_mean = np.asarray(norm["features"]["mean"], dtype=np.float32)
        self.fine_scale = np.asarray(norm["features"]["scale"], dtype=np.float32)
        self.coarse_mean = np.asarray(norm["coarse_features"]["mean"], dtype=np.float32)
        self.coarse_scale = np.asarray(norm["coarse_features"]["scale"], dtype=np.float32)

        self.encoder = InfernoAudioEncoder.from_h5(self.bundle_dir / "encoder/encoder.h5", self.device)
        self.intensity_model = InfernoIntensityTCN.from_keras(self.bundle_dir / "intensity/best.keras", self.device)
        self.timing_model = InfernoTimingTCN.from_keras(self.bundle_dir / "timing/best.keras", self.device)

    @staticmethod
    def _extract_raw_16k_features(wav_16k: np.ndarray) -> dict[str, np.ndarray]:
        duration = len(wav_16k) / INFERNO_SR_BEAT
        frame_count = (len(wav_16k) + INFERNO_HOP - 1) // INFERNO_HOP
        frame_times = np.arange(frame_count, dtype=np.float64) * (INFERNO_HOP / INFERNO_SR_BEAT)
        padded = np.pad(wav_16k, (INFERNO_FFT // 2, INFERNO_FFT // 2))
        power = librosa.feature.melspectrogram(
            y=padded,
            sr=INFERNO_SR_BEAT,
            n_fft=INFERNO_FFT,
            hop_length=INFERNO_HOP,
            n_mels=INFERNO_MELS,
            center=False,
            power=2.0,
            window="hann",
            htk=False,
            norm="slaney",
            fmin=0.0,
            fmax=INFERNO_SR_BEAT / 2,
        ).T[:frame_count].astype(np.float32)
        volume = power.sum(axis=1, dtype=np.float64)
        onset = np.maximum(np.diff(power, axis=0, prepend=power[:1]), 0.0).sum(axis=1, dtype=np.float64)
        linear = np.column_stack((power, volume, onset))
        fine_log = np.log1p(linear).astype(np.float32)

        bins = np.floor(frame_times).astype(np.int64)
        bin_count = max(1, int(math.ceil(duration)))
        durations = np.minimum(1.0, np.maximum(1e-3, duration - np.arange(bin_count))).astype(np.float32)
        coarse_rows = []
        for idx in range(bin_count):
            sel = linear[bins == idx]
            coarse_rows.append(np.log1p(sel.mean(axis=0)) if len(sel) else np.zeros(INFERNO_FEATURES))
        coarse_log = np.vstack(coarse_rows).astype(np.float32)
        return {
            "duration": np.float64(duration),
            "frame_times": frame_times,
            "fine_log": fine_log,
            "coarse_log": coarse_log,
            "bin_durations": durations,
        }

    @staticmethod
    def _encoder_patches(wav_14800: np.ndarray, times: np.ndarray) -> np.ndarray:
        if len(times) == 0:
            return np.empty((0, 24, 20, 1), dtype=np.float32)
        half = INFERNO_ENC_PATCH // 2
        patches = np.zeros((len(times), INFERNO_ENC_PATCH), dtype=np.float32)
        centers = np.around(times * INFERNO_SR_ENC).astype(np.int64)
        n_samp = len(wav_14800)
        for idx, c in enumerate(centers):
            start = int(c - half)
            end = int(c + half)
            lo = max(0, start)
            hi = min(n_samp, end)
            if hi > lo:
                patches[idx, lo - start : hi - start] = wav_14800[lo:hi]
        patches = np.abs(patches) * 100.0
        _, _, power = signal.spectrogram(
            patches,
            fs=INFERNO_SR_ENC,
            window="hann",
            nperseg=1480,
            noverlap=15,
            detrend=False,
            axis=1,
        )
        spectra = np.log(power.transpose(0, 2, 1).astype(np.float32) + 1e-10)
        spectra -= spectra.min(axis=(1, 2), keepdims=True)
        frames = spectra.reshape(-1, spectra.shape[-1])
        resized = np.asarray(Image.fromarray(frames).resize((24, frames.shape[0])))
        resized = resized.reshape(len(times), spectra.shape[1], -1).transpose(0, 2, 1)
        out = np.empty((len(times), 24, 20, 1), dtype=np.float32)
        out[:, :, :, 0] = resized
        return out

    @torch.inference_mode()
    def extract_encoder_latents(self, wav_14800: np.ndarray, query_times: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """InfernoSaber FixedEncoder と同一の 0.5s グリッド正規化＋グリッド推論を 1 パスで行い、
        2.0 秒窓の滑らかな潜在軌跡を任意クエリ時刻へ高速線形補間して [N, 16] を返す。"""
        duration = len(wav_14800) / INFERNO_SR_ENC
        grid = np.arange(0.0, max(0.01, duration - 1e-4), 0.5, dtype=np.float64)
        grid_patches = self._encoder_patches(wav_14800, grid)
        if len(grid_patches) == 0:
            return np.zeros((len(query_times), 16), dtype=np.float32)
        pmin = float(grid_patches.min())
        pmax = float(grid_patches.max())
        scale = (pmax - pmin) if pmax > pmin else 1.0
        grid_patches = (grid_patches - pmin) / scale

        z_grid = np.empty((len(grid), 16), dtype=np.float32)
        for s in range(0, len(grid), batch_size):
            t_in = torch.from_numpy(grid_patches[s : s + batch_size]).to(self.device, non_blocking=True)
            z_grid[s : s + batch_size] = self.encoder(t_in).cpu().numpy()

        q = np.clip(np.asarray(query_times, dtype=np.float64), 0.0, float(grid[-1]))
        latents = np.empty((len(q), 16), dtype=np.float32)
        for d in range(16):
            latents[:, d] = np.interp(q, grid, z_grid[:, d])
        return latents

    @torch.inference_mode()
    def extract_intensity_and_timing(
        self,
        wav_16k: np.ndarray,
        bpm: float,
        requested_nps_list: tuple[float, ...] = (2.5, 6.0),
    ) -> dict[str, Any]:
        """InfernoSaber Intensity ResTCN (1Hz) と Timing ResTCN (100Hz) を GPU バッチ推論。"""
        raw = self._extract_raw_16k_features(wav_16k)
        duration = float(raw["duration"])
        fine_norm = ((raw["fine_log"] - self.fine_mean) / self.fine_scale).astype(np.float32)
        coarse_norm = ((raw["coarse_log"] - self.coarse_mean) / self.coarse_scale).astype(np.float32)
        bin_durs = raw["bin_durations"]
        frame_times = raw["frame_times"]
        n_frames = len(frame_times)

        # 1. Intensity ResTCN
        c_in = torch.from_numpy(coarse_norm[None]).to(self.device)
        d_in = torch.from_numpy(bin_durs[None]).to(self.device)
        m_in = torch.ones((1, len(bin_durs)), dtype=torch.bool, device=self.device)
        shares = self.intensity_model(c_in, d_in, m_in)[0].cpu().numpy()  # [S]
        relative_intensity = (shares * duration / np.maximum(bin_durs, 1e-3)).astype(np.float32)

        # 2. Timing ResTCN（全チャンクを一括 GPU バッチ推論）
        bins = np.minimum((frame_times / 1.0).astype(np.int64), len(bin_durs) - 1)
        rel_per_frame = relative_intensity[bins]

        timing_probs_by_nps: dict[float, np.ndarray] = {}
        starts = list(range(0, n_frames, INFERNO_TIMING_CORE))
        n_chunks = len(starts)

        for req_nps in requested_nps_list:
            local_rates = (shares * req_nps * duration / np.maximum(bin_durs, 1e-3)).astype(np.float32)
            cond_all = np.column_stack(
                (
                    rel_per_frame,
                    np.full(n_frames, req_nps / 10.0, dtype=np.float32),
                    local_rates[bins] / 10.0,
                    np.full(n_frames, bpm / 120.0, dtype=np.float32),
                )
            ).astype(np.float32)

            a_batch = np.zeros((n_chunks, INFERNO_TIMING_WINDOW, INFERNO_FEATURES), dtype=np.float32)
            c_batch = np.zeros((n_chunks, INFERNO_TIMING_WINDOW, 4), dtype=np.float32)
            m_batch = np.zeros((n_chunks, INFERNO_TIMING_WINDOW), dtype=bool)
            for ci, st in enumerate(starts):
                lo = max(0, st - INFERNO_TIMING_HALO)
                hi = min(n_frames, st + INFERNO_TIMING_CORE + INFERNO_TIMING_HALO)
                dest = lo - (st - INFERNO_TIMING_HALO)
                a_batch[ci, dest : dest + hi - lo] = fine_norm[lo:hi]
                c_batch[ci, dest : dest + hi - lo] = cond_all[lo:hi]
                m_batch[ci, dest : dest + hi - lo] = True

            probs = np.empty((n_frames, 3), dtype=np.float32)
            bs = 16
            for b0 in range(0, n_chunks, bs):
                b1 = min(n_chunks, b0 + bs)
                out = self.timing_model(
                    torch.from_numpy(a_batch[b0:b1]).to(self.device),
                    torch.from_numpy(c_batch[b0:b1]).to(self.device),
                    torch.from_numpy(m_batch[b0:b1]).to(self.device),
                ).cpu().numpy()
                for k, ci in enumerate(range(b0, b1)):
                    st = starts[ci]
                    valid = min(INFERNO_TIMING_CORE, n_frames - st)
                    probs[st : st + valid] = out[k, :valid]
            timing_probs_by_nps[req_nps] = probs

        return {
            "duration": duration,
            "frame_times": frame_times,
            "fine_log": raw["fine_log"],
            "intensity_shares": shares,
            "relative_intensity": relative_intensity,
            "timing_probs": timing_probs_by_nps,
        }

    def extract_beat_grid_features(
        self,
        audio_source: str | Path | bytes,
        bpm: float,
        offset_sec: float = 0.0,
        step_beats: float = 0.25,
        max_beats: float | None = None,
    ) -> dict[str, Any]:
        """16分グリッド同期の 63 次元深層楽曲特徴量テンソル [T, 63] を一括抽出する。"""
        wav_16k, wav_14800 = decode_mono_waveforms(audio_source)
        spb = 60.0 / float(bpm)
        duration = len(wav_16k) / INFERNO_SR_BEAT

        if max_beats is None:
            usable_sec = max(0.0, duration - offset_sec)
            n_steps = max(16, int(math.floor((usable_sec / spb) / step_beats)) + 1)
        else:
            n_steps = max(16, int(math.floor(max_beats / step_beats)) + 1)

        beats = np.arange(n_steps, dtype=np.float64) * step_beats
        times = offset_sec + beats * spb
        valid_mask = (times >= 0.0) & (times < duration - 0.02)

        # (1) InfernoSaber Intensity + Timing (100Hz)
        it = self.extract_intensity_and_timing(wav_16k, bpm=bpm, requested_nps_list=(2.5, 6.0))
        rel_int = it["relative_intensity"]  # 1Hz [S]
        fine_log = it["fine_log"]  # [F, 82]
        n_frames = len(fine_log)
        p_lo = it["timing_probs"][2.5]  # [F, 3]
        p_hi = it["timing_probs"][6.0]  # [F, 3]

        # (2) InfernoSaber Audio Encoder Latents [T, 16]（0.5sグリッド1パス抽出＋線形補間で8倍高速＆完全滑らか）
        z_all = self.extract_encoder_latents(wav_14800, times)  # [T, 16]

        # Z の 1 拍差分（場面・曲調変化量）
        steps_per_beat = max(1, int(round(1.0 / step_beats)))
        z_prev = np.roll(z_all, steps_per_beat, axis=0)
        z_prev[:steps_per_beat] = z_all[0]
        dz_norm = np.linalg.norm(z_all - z_prev, axis=1)
        denom = np.maximum(np.linalg.norm(z_all, axis=1) * np.linalg.norm(z_prev, axis=1), 1e-6)
        dz_cos = 1.0 - np.clip(np.sum(z_all * z_prev, axis=1) / denom, -1.0, 1.0)

        # (3) Intensity 特徴 (3次元)
        sec_idx = np.clip(times, 0.0, max(0.0, len(rel_int) - 1.001))
        i_val = np.interp(sec_idx, np.arange(len(rel_int)), rel_int).astype(np.float32)
        i_prev = np.interp(np.maximum(0.0, sec_idx - 1.5), np.arange(len(rel_int)), rel_int).astype(np.float32)
        i_next = np.interp(np.minimum(len(rel_int) - 1.0, sec_idx + 1.5), np.arange(len(rel_int)), rel_int).astype(np.float32)
        i_slope = np.clip(i_next - i_prev, -3.0, 3.0)
        i_rank = (np.argsort(np.argsort(i_val)) / max(1.0, float(n_steps - 1))).astype(np.float32)

        # (4) Timing 特徴 (6次元: ±25ms窓内最大値で 16 分グリッドの微小ジッタを吸収)
        f_centers = np.clip(np.around(times * 100.0).astype(np.int64), 0, n_frames - 1)
        t_feats = np.zeros((n_steps, 6), dtype=np.float32)
        for idx, fc in enumerate(f_centers):
            lo_f = max(0, fc - 2)
            hi_f = min(n_frames, fc + 3)
            w_lo = p_lo[lo_f:hi_f]
            w_hi = p_hi[lo_f:hi_f]
            t_feats[idx, 0] = float(w_lo[:, 1].max())
            t_feats[idx, 1] = float(w_lo[:, 2].max())
            t_feats[idx, 2] = float((1.0 - w_lo[:, 0]).max())
            t_feats[idx, 3] = float(w_hi[:, 1].max())
            t_feats[idx, 4] = float(w_hi[:, 2].max())
            t_feats[idx, 5] = float((1.0 - w_hi[:, 0]).max())

        # (5) 帯域エネルギー・オンセット・サステイン (12次元)
        b_lo = fine_log[:, 0:12].mean(axis=1)
        b_ml = fine_log[:, 12:30].mean(axis=1)
        b_vo = fine_log[:, 30:55].mean(axis=1)
        b_hi = fine_log[:, 55:80].mean(axis=1)
        b_mat = np.column_stack((b_lo, b_ml, b_vo, b_hi))  # [F, 4]
        # 曲内 Z-score 正規化
        b_norm = (b_mat - b_mat.mean(axis=0, keepdims=True)) / np.maximum(b_mat.std(axis=0, keepdims=True), 1e-4)
        b_diff = np.maximum(np.diff(b_mat, axis=0, prepend=b_mat[:1]), 0.0)
        b_diff_norm = b_diff / np.maximum(np.percentile(b_diff, 95, axis=0, keepdims=True), 1e-4)

        band_feats = np.zeros((n_steps, 12), dtype=np.float32)
        for idx, fc in enumerate(f_centers):
            lo_f = max(0, fc - 2)
            hi_f = min(n_frames, fc + 3)
            s_hi = min(n_frames, fc + 25)  # 0.25s 先までの持続（レール判定に効く！）
            band_feats[idx, 0:4] = b_norm[lo_f:hi_f].mean(axis=0)
            band_feats[idx, 4:8] = np.clip(b_diff_norm[lo_f:hi_f].max(axis=0), 0.0, 3.0)
            band_feats[idx, 8:12] = b_norm[fc:s_hi].mean(axis=0) if s_hi > fc else b_norm[fc]

        # (6) 12 音クロマ + 前小節/前4小節との音楽的反復類似度 (14次元)
        chroma = librosa.feature.chroma_stft(y=wav_16k, sr=INFERNO_SR_BEAT, n_fft=2048, hop_length=320)  # 50Hz [12, Fc]
        c_idx = np.clip(np.around(times * 50.0).astype(np.int64), 0, chroma.shape[1] - 1)
        ch_grid = chroma[:, c_idx].T.astype(np.float32)  # [T, 12]
        # 16 拍（4小節）前・32 拍（8小節）前とのクロマ＋Audio Latent 類似度（サビ反復・場面転換の直接手掛かり！）
        s16 = 16 * steps_per_beat
        s32 = 32 * steps_per_beat
        rep16 = np.zeros(n_steps, dtype=np.float32)
        rep32 = np.zeros(n_steps, dtype=np.float32)
        combo = np.concatenate([ch_grid, z_all / np.maximum(np.linalg.norm(z_all, axis=1, keepdims=True), 1e-4)], axis=1)
        combo_n = combo / np.maximum(np.linalg.norm(combo, axis=1, keepdims=True), 1e-4)
        if n_steps > s16:
            rep16[s16:] = np.sum(combo_n[s16:] * combo_n[:-s16], axis=1)
        if n_steps > s32:
            rep32[s32:] = np.sum(combo_n[s32:] * combo_n[:-s32], axis=1)

        # (7) 拍位置・小節位置・曲進行度 (10次元)
        pos_feats = np.column_stack(
            (
                np.sin(2.0 * np.pi * (beats % 1.0)),
                np.cos(2.0 * np.pi * (beats % 1.0)),
                np.sin(2.0 * np.pi * ((beats % 4.0) / 4.0)),
                np.cos(2.0 * np.pi * ((beats % 4.0) / 4.0)),
                np.sin(2.0 * np.pi * ((beats % 16.0) / 16.0)),
                np.cos(2.0 * np.pi * ((beats % 16.0) / 16.0)),
                np.sin(2.0 * np.pi * ((beats % 32.0) / 32.0)),
                np.cos(2.0 * np.pi * ((beats % 32.0) / 32.0)),
                np.clip(times / max(duration, 1.0), 0.0, 1.0),
                np.full(n_steps, float(bpm) / 150.0, dtype=np.float32),
            )
        ).astype(np.float32)

        # 全 63 次元を結合: 16 + 2 + 3 + 6 + 12 + 12 + 2 + 10 = 63
        feats = np.concatenate(
            [
                z_all,  # 0..15: InfernoSaber Audio Encoder latent
                dz_norm[:, None].astype(np.float32),  # 16: latent change magnitude
                dz_cos[:, None].astype(np.float32),  # 17: latent cosine shift
                i_val[:, None],  # 18: InfernoSaber relative intensity
                i_slope[:, None],  # 19: InfernoSaber intensity slope (buildup/drop)
                i_rank[:, None],  # 20: intensity percentile rank
                t_feats,  # 21..26: InfernoSaber timing probs (lo/hi x 1/2/any)
                band_feats,  # 27..38: 4-band level/onset/sustain
                ch_grid,  # 39..50: 12-bin chroma
                rep16[:, None],  # 51: 4-bar repetition similarity
                rep32[:, None],  # 52: 8-bar repetition similarity
                pos_feats,  # 53..62: beat/bar/phrase phase & song progress & bpm
            ],
            axis=1,
        ).astype(np.float32)
        assert feats.shape == (n_steps, AUDIO_FEAT_DIM), f"Unexpected feature shape: {feats.shape}"

        # 無効（曲範囲外）ステップは 0 埋め
        feats[~valid_mask] = 0.0
        return {
            "features": feats,
            "beats": beats.astype(np.float32),
            "times": times.astype(np.float32),
            "valid_mask": valid_mask,
            "duration_sec": duration,
            "relative_intensity_1hz": rel_int,
            "audio_latents": z_all,
            "timing_any_hi": t_feats[:, 5],
            "timing_two_hi": t_feats[:, 4],
        }


if __name__ == "__main__":
    import argparse
    import time

    ap = argparse.ArgumentParser(description="InfernoSaber 深層楽曲解析テスト")
    ap.add_argument("audio", type=Path, help="音声ファイル (.mp3 / .ogg / .wav)")
    ap.add_argument("--bpm", type=float, default=180.0)
    ap.add_argument("--offset-ms", type=float, default=0.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ext = InfernoSaberExtractor()
    t1 = time.perf_counter()
    res = ext.extract_beat_grid_features(args.audio, bpm=args.bpm, offset_sec=args.offset_ms / 1000.0)
    t2 = time.perf_counter()
    f = res["features"]
    print(
        f"device={ext.device} | load={t1 - t0:.2f}s | extract={t2 - t1:.2f}s | "
        f"shape={f.shape} | finite={bool(np.isfinite(f).all())}"
    )
    ri = res["relative_intensity_1hz"]
    print(f"Intensity (1Hz, len={len(ri)}): min={ri.min():.2f}, med={np.median(ri):.2f}, max={ri.max():.2f}")
    # 10 秒刻みの盛り上がり曲線サンプルを表示
    sample_str = " ".join(f"{s:3d}s:{ri[s]:.2f}" for s in range(0, len(ri), 15))
    print("Intensity timeline:", sample_str)
    print(
        f"Timing hi-diff: mean P(any)={res['timing_any_hi'].mean():.3f}, "
        f"mean P(two)={res['timing_two_hi'].mean():.3f}, "
        f"Z std={res['audio_latents'].std():.3f}"
    )
