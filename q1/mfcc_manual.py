#!/usr/bin/env python3
"""
Manual MFCC / Cepstrum Engine
=============================================================
Implements the full pipeline WITHOUT librosa.feature.mfcc:
  1. Pre-emphasis
  2. Framing
  3. Windowing  (Hamming / Hanning / Rectangular / Blackman)
  4. FFT → Power Spectrum
  5. Mel-Filterbank application
  6. Log-compression
  7. Discrete Cosine Transform (DCT) → MFCC coefficients
  8. Liftering, Delta / Delta-Delta, CMVN (optional)

Also exposes compute_cepstrum() used by voiced_unvoiced.py.
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.fftpack import dct as scipy_dct


# ─── 1. Pre-emphasis ──────────────────────────────────────────────────────────

def pre_emphasis(signal: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """High-pass filter: y[n] = x[n] - coeff * x[n-1]."""
    return np.append(signal[0], signal[1:] - coeff * signal[:-1])


# ─── 2. Framing ───────────────────────────────────────────────────────────────

def frame_signal(signal: np.ndarray, frame_length: int,
                 frame_step: int) -> np.ndarray:
    """Split signal into overlapping frames.  Shape: (n_frames, frame_length)."""
    sig_len = len(signal)
    n_frames = 1 + max(0, (sig_len - frame_length) // frame_step)
    idx = (np.tile(np.arange(frame_length), (n_frames, 1))
           + np.tile(np.arange(n_frames) * frame_step, (frame_length, 1)).T)
    # Pad signal so all indices are valid
    padded = np.pad(signal, (0, frame_length), mode='constant')
    return padded[idx.astype(np.int32)]


# ─── 3. Windowing ─────────────────────────────────────────────────────────────

def get_window(N: int, window_type: str = "hamming") -> np.ndarray:
    """Return a 1-D window of length N."""
    n = np.arange(N)
    if window_type == "hamming":
        return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))
    if window_type == "hanning":
        return 0.5 * (1.0 - np.cos(2 * np.pi * n / (N - 1)))
    if window_type == "rectangular":
        return np.ones(N)
    if window_type == "blackman":
        return (0.42
                - 0.5  * np.cos(2 * np.pi * n / (N - 1))
                + 0.08 * np.cos(4 * np.pi * n / (N - 1)))
    raise ValueError(f"Unknown window_type='{window_type}'")


def apply_window(frames: np.ndarray,
                 window_type: str = "hamming") -> np.ndarray:
    """Multiply each frame by the chosen window."""
    return frames * get_window(frames.shape[1], window_type)


# ─── 4. FFT → Power Spectrum ──────────────────────────────────────────────────

def compute_power_spectrum(frames: np.ndarray, NFFT: int = 512) -> np.ndarray:
    """Real FFT → power spectrum.  Shape: (n_frames, NFFT//2 + 1)."""
    mag = np.abs(np.fft.rfft(frames, n=NFFT))
    return (1.0 / NFFT) * mag ** 2


# ─── 5. Mel Filterbank ────────────────────────────────────────────────────────

def hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(num_filters: int, NFFT: int, sample_rate: int,
                   low_freq: float = 0.0,
                   high_freq: float = None) -> np.ndarray:
    """Build triangular Mel filterbank matrix.
    Returns array of shape (num_filters, NFFT//2 + 1).
    """
    if high_freq is None:
        high_freq = sample_rate / 2.0

    low_mel  = hz_to_mel(low_freq)
    high_mel = hz_to_mel(high_freq)
    mel_pts  = np.linspace(low_mel, high_mel, num_filters + 2)
    hz_pts   = mel_to_hz(mel_pts)
    bins     = np.floor((NFFT + 1) * hz_pts / sample_rate).astype(int)

    fbank = np.zeros((num_filters, NFFT // 2 + 1))
    for m in range(1, num_filters + 1):
        f_lo, f_c, f_hi = bins[m - 1], bins[m], bins[m + 1]
        for k in range(f_lo, f_c):
            if f_c > f_lo:
                fbank[m - 1, k] = (k - f_lo) / (f_c - f_lo)
        for k in range(f_c, f_hi):
            if f_hi > f_c:
                fbank[m - 1, k] = (f_hi - k) / (f_hi - f_c)
    return fbank


# ─── 6. Log Compression ───────────────────────────────────────────────────────

def log_compression(fb_energies: np.ndarray,
                    floor: float = 1e-10) -> np.ndarray:
    """Natural log with floor to prevent log(0)."""
    return np.log(np.maximum(fb_energies, floor))


# ─── 7. DCT → MFCC ───────────────────────────────────────────────────────────

def apply_dct(log_fb: np.ndarray, num_ceps: int = 13) -> np.ndarray:
    """Type-II DCT (orthonormal) along filter dimension → MFCC."""
    return scipy_dct(log_fb, type=2, axis=-1, norm='ortho')[:, :num_ceps]


# ─── 8. Liftering ─────────────────────────────────────────────────────────────

def lifter(cepstra: np.ndarray, L: int = 22) -> np.ndarray:
    """Sinusoidal liftering to equalise dynamic range of coefficients."""
    n = np.arange(cepstra.shape[1])
    lift = 1.0 + (L / 2.0) * np.sin(np.pi * n / L)
    return cepstra * lift


# ─── Delta / Delta-Delta ──────────────────────────────────────────────────────

def delta(feat: np.ndarray, N: int = 2) -> np.ndarray:
    """Compute first-order delta features."""
    n_frames = feat.shape[0]
    denom = 2.0 * sum(i ** 2 for i in range(1, N + 1))
    padded = np.pad(feat, ((N, N), (0, 0)), mode='edge')
    d = np.zeros_like(feat)
    for t in range(n_frames):
        d[t] = np.dot(np.arange(-N, N + 1), padded[t:t + 2 * N + 1]) / denom
    return d


# ─── CMVN ─────────────────────────────────────────────────────────────────────

def cmvn(features: np.ndarray) -> np.ndarray:
    """Cepstral Mean and Variance Normalisation."""
    mu  = features.mean(axis=0)
    std = features.std(axis=0) + 1e-8
    return (features - mu) / std


# ─── Real Cepstrum (frame-level) ──────────────────────────────────────────────

def compute_cepstrum(frame: np.ndarray, NFFT: int = 512) -> np.ndarray:
    """Real cepstrum of a single frame: IFFT( log|FFT(frame)| )."""
    spectrum  = np.fft.rfft(frame, NFFT)
    log_spec  = np.log(np.abs(spectrum) + 1e-10)
    cepstrum  = np.fft.irfft(log_spec)
    return cepstrum


def compute_frame_cepstra(signal: np.ndarray, sample_rate: int,
                           frame_size: float = 0.025,
                           frame_stride: float = 0.010,
                           NFFT: int = 512,
                           window_type: str = "hamming") -> np.ndarray:
    """Compute real cepstrum for every frame.  Returns (n_frames, NFFT)."""
    fl = int(round(frame_size   * sample_rate))
    fs = int(round(frame_stride * sample_rate))
    frames  = frame_signal(signal.astype(float), fl, fs)
    windowed = apply_window(frames, window_type)
    return np.array([compute_cepstrum(f, NFFT) for f in windowed])


# ─── Full MFCC Pipeline ───────────────────────────────────────────────────────

def extract_mfcc(signal: np.ndarray, sample_rate: int,
                 num_ceps:       int   = 13,
                 num_filters:    int   = 26,
                 frame_size:     float = 0.025,
                 frame_stride:   float = 0.010,
                 NFFT:           int   = 512,
                 pre_emph_coeff: float = 0.97,
                 window_type:    str   = "hamming",
                 low_freq:       float = 0.0,
                 high_freq:      float = None,
                 with_deltas:    bool  = True,
                 apply_liftering:bool  = True,
                 apply_cmvn:     bool  = True) -> dict:
    """
    Full MFCC extraction pipeline.
    Returns a dict with intermediate products at every stage.
    """
    r = {}

    # 1 ─ Pre-emphasis
    r['emphasized'] = pre_emphasis(signal.astype(float), pre_emph_coeff)

    # 2 ─ Framing
    fl = int(round(frame_size   * sample_rate))
    fs = int(round(frame_stride * sample_rate))
    r['frames'] = frame_signal(r['emphasized'], fl, fs)

    # 3 ─ Windowing
    r['windowed'] = apply_window(r['frames'], window_type)

    # 4 ─ Power Spectrum
    r['power_spectrum'] = compute_power_spectrum(r['windowed'], NFFT)

    # 5 ─ Mel Filterbank
    fbank_mat           = mel_filterbank(num_filters, NFFT, sample_rate,
                                         low_freq, high_freq or sample_rate / 2)
    r['filter_banks']   = np.dot(r['power_spectrum'], fbank_mat.T)

    # 6 ─ Log Compression
    r['log_filter_banks'] = log_compression(r['filter_banks'])

    # 7 ─ DCT → raw MFCC
    r['mfcc_raw'] = apply_dct(r['log_filter_banks'], num_ceps)

    # 8 ─ Liftering
    feat = lifter(r['mfcc_raw']) if apply_liftering else r['mfcc_raw'].copy()
    r['mfcc_lifted'] = feat

    # 9 ─ Delta + Delta-Delta
    if with_deltas:
        d  = delta(feat)
        dd = delta(d)
        feat = np.concatenate([feat, d, dd], axis=1)
    r['mfcc_with_deltas'] = feat

    # 10 ─ CMVN
    feat = cmvn(feat) if apply_cmvn else feat
    r['mfcc_final'] = feat

    return r


# ─── Visualisation ────────────────────────────────────────────────────────────

def plot_pipeline_steps(results: dict, sample_rate: int,
                        save_path: str = None) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))

    axes[0, 0].plot(results['emphasized'][:2000], lw=0.5, color='steelblue')
    axes[0, 0].set_title('Pre-emphasized Signal'); axes[0, 0].set_xlabel('Sample')

    axes[0, 1].plot(results['power_spectrum'][len(results['power_spectrum'])//2],
                    lw=0.7, color='darkorange')
    axes[0, 1].set_title('Power Spectrum (middle frame)')
    axes[0, 1].set_xlabel('FFT bin')

    axes[1, 0].imshow(results['filter_banks'].T, aspect='auto',
                      origin='lower', cmap='viridis')
    axes[1, 0].set_title('Mel Filterbank Energies')
    axes[1, 0].set_xlabel('Frame'); axes[1, 0].set_ylabel('Filter')

    axes[1, 1].imshow(results['log_filter_banks'].T, aspect='auto',
                      origin='lower', cmap='viridis')
    axes[1, 1].set_title('Log-Mel Spectrogram')
    axes[1, 1].set_xlabel('Frame'); axes[1, 1].set_ylabel('Filter')

    axes[2, 0].imshow(results['mfcc_lifted'].T, aspect='auto',
                      origin='lower', cmap='jet')
    axes[2, 0].set_title('MFCC after Liftering')
    axes[2, 0].set_xlabel('Frame'); axes[2, 0].set_ylabel('Coefficient')

    axes[2, 1].imshow(results['mfcc_final'].T, aspect='auto',
                      origin='lower', cmap='jet')
    axes[2, 1].set_title('Final MFCC + Δ + ΔΔ (CMVN)')
    axes[2, 1].set_xlabel('Frame'); axes[2, 1].set_ylabel('Feature dim')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    plt.show()


def plot_filterbank(fbank: np.ndarray, sample_rate: int, NFFT: int,
                    save_path: str = None) -> None:
    freqs = np.linspace(0, sample_rate / 2, NFFT // 2 + 1)
    plt.figure(figsize=(10, 4))
    for f in fbank:
        plt.plot(freqs, f, lw=0.9)
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude')
    plt.title(f'Mel Filterbank ({fbank.shape[0]} filters)')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description='Manual MFCC Extraction Engine')
    p.add_argument("audio", nargs="?", default="q1/audio/sample.wav")
    p.add_argument('--num_ceps',       type=int,   default=13)
    p.add_argument('--num_filters',    type=int,   default=26)
    p.add_argument('--frame_size',     type=float, default=0.025,
                   help='Frame size in seconds')
    p.add_argument('--frame_stride',   type=float, default=0.010,
                   help='Frame stride in seconds')
    p.add_argument('--nfft',           type=int,   default=512)
    p.add_argument('--window',         choices=['hamming','hanning',
                                                'rectangular','blackman'],
                   default='hamming')
    p.add_argument('--pre_emph',       type=float, default=0.97)
    p.add_argument('--no_deltas',      action='store_true')
    p.add_argument('--no_lifter',      action='store_true')
    p.add_argument('--no_cmvn',        action='store_true')
    p.add_argument('--output_dir',     default='./q1_outputs')
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.audio))[0]

    signal, sr = sf.read(args.audio)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    print(f"Loaded : {args.audio}  |  SR={sr} Hz  |  "
          f"Duration={len(signal)/sr:.2f}s")

    results = extract_mfcc(
        signal, sr,
        num_ceps=args.num_ceps, num_filters=args.num_filters,
        frame_size=args.frame_size, frame_stride=args.frame_stride,
        NFFT=args.nfft, pre_emph_coeff=args.pre_emph,
        window_type=args.window,
        with_deltas=not args.no_deltas,
        apply_liftering=not args.no_lifter,
        apply_cmvn=not args.no_cmvn,
    )
    print(f"MFCC shape : {results['mfcc_final'].shape}")
    np.save(os.path.join(args.output_dir, 'mfcc_features.npy'),
            results['mfcc_final'])

    plot_pipeline_steps(
        results, sr,
        save_path=os.path.join(args.output_dir, 'mfcc_pipeline.png'))
    fbank = mel_filterbank(args.num_filters, args.nfft, sr)
    plot_filterbank(
        fbank, sr, args.nfft,
        save_path=os.path.join(args.output_dir, 'mel_filterbank.png'))
    print(f"Outputs saved to {args.output_dir}/")


if __name__ == '__main__':
    main()
