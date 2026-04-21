#!/usr/bin/env python3
"""
Voiced / Unvoiced / Silence Boundary Detection via Cepstral Analysis
=============================================================
Uses the cepstrum's quefrency structure:
  • Low-quefrency  region (< ~1.5 ms) → vocal-tract envelope
  • High-quefrency region (> ~2.5 ms) → pitch / periodicity

A frame is classified as:
  • 'silence'   – below energy threshold
  • 'voiced'    – strong high-quefrency cepstral peak + low ZCR
  • 'unvoiced'  – weak pitch peak and / or high ZCR

Outputs: voiced_unvoiced.png  and  segments.json
"""

import argparse
import json
import os
from dataclasses import dataclass, asdict
from typing import List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import medfilt

from mfcc_manual import (frame_signal, apply_window, compute_cepstrum,
                          pre_emphasis)


# ─── Quefrency analysis ───────────────────────────────────────────────────────

def pitch_from_cepstrum(cepstrum: np.ndarray,
                        sample_rate: int,
                        f0_min: float = 60.0,
                        f0_max: float = 450.0) -> Tuple[float, float]:
    """
    Return (F0_Hz, peak_strength) by searching the pitch-quefrency window.
    peak_strength is normalised by the max cepstral value in the window.
    """
    q_lo = max(1, int(sample_rate / f0_max))
    q_hi = min(int(sample_rate / f0_min), len(cepstrum) - 1)
    if q_lo >= q_hi:
        return 0.0, 0.0
    region = cepstrum[q_lo:q_hi]
    peak_i = int(np.argmax(np.abs(region)))
    peak_v = float(np.abs(region[peak_i]))
    q_abs  = peak_i + q_lo
    f0     = float(sample_rate / q_abs) if q_abs > 0 else 0.0
    return f0, peak_v


def low_quefrency_energy(cepstrum: np.ndarray,
                          sample_rate: int,
                          cutoff_ms: float = 1.5) -> float:
    """Energy in the vocal-tract (low-quefrency) region."""
    q_cut = int(cutoff_ms * sample_rate / 1000.0)
    return float(np.sum(cepstrum[:q_cut] ** 2))


# ─── Frame-level features ─────────────────────────────────────────────────────

def frame_energy(frames: np.ndarray) -> np.ndarray:
    return np.sum(frames ** 2, axis=1)


def zero_crossing_rate(frames: np.ndarray) -> np.ndarray:
    diffs = np.abs(np.diff(np.sign(frames), axis=1))
    return np.sum(diffs, axis=1) / (2.0 * frames.shape[1])


# ─── Classification ───────────────────────────────────────────────────────────

def classify_voiced_unvoiced(signal: np.ndarray,
                               sample_rate: int,
                               frame_size:          float = 0.025,
                               frame_stride:        float = 0.010,
                               NFFT:                int   = 512,
                               voiced_threshold:    float = 0.30,
                               energy_threshold_db: float = -40.0,
                               zcr_threshold:       float = 0.15,
                               smooth_window:       int   = 5) -> dict:
    """
    Classify every frame as 'voiced', 'unvoiced', or 'silence'.

    Decision logic per frame:
      1. energy_db < energy_threshold_db → silence
      2. normalised pitch-strength > voiced_threshold AND zcr < zcr_threshold → voiced
      3. else → unvoiced
    """
    fl = int(round(frame_size   * sample_rate))
    fs = int(round(frame_stride * sample_rate))

    emph    = pre_emphasis(signal.astype(float))
    frames  = frame_signal(emph, fl, fs)
    wnd     = apply_window(frames, 'hamming')

    cepstra = np.array([compute_cepstrum(f, NFFT) for f in wnd])
    times   = (np.arange(len(frames)) * fs + fl / 2.0) / sample_rate

    energies = frame_energy(frames)
    zcr      = zero_crossing_rate(frames)
    energy_db = 10.0 * np.log10(energies / (np.max(energies) + 1e-10) + 1e-10)

    # Pitch per frame
    f0_arr = np.zeros(len(frames))
    ps_arr = np.zeros(len(frames))
    for i, c in enumerate(cepstra):
        f0, ps = pitch_from_cepstrum(c, sample_rate)
        f0_arr[i] = f0
        ps_arr[i] = ps

    max_ps = np.percentile(ps_arr, 95) + 1e-10
    norm_ps = ps_arr / max_ps

    # Raw labels
    labels = []
    for i in range(len(frames)):
        if energy_db[i] < energy_threshold_db:
            labels.append('silence')
        elif norm_ps[i] > voiced_threshold and zcr[i] < zcr_threshold:
            labels.append('voiced')
        else:
            labels.append('unvoiced')

    # Smooth
    lmap  = {'silence': 0, 'unvoiced': 1, 'voiced': 2}
    imap  = {0: 'silence', 1: 'unvoiced', 2: 'voiced'}
    num   = np.array([lmap[l] for l in labels])
    num   = medfilt(num.astype(float), smooth_window).astype(int)
    labels = np.array([imap[n] for n in num])

    return {
        'labels':          labels,
        'frame_times':     times,
        'energy_db':       energy_db,
        'zcr':             zcr,
        'pitch_hz':        f0_arr,
        'pitch_strength':  ps_arr,
        'norm_pitch_str':  norm_ps,
        'cepstra':         cepstra,
        'frame_length':    fl,
        'frame_step':      fs,
    }


# ─── Boundary / Segment extraction ───────────────────────────────────────────

def detect_boundaries(labels: np.ndarray,
                       frame_times: np.ndarray) -> Tuple[list, list]:
    """
    Return (segments, boundaries).

    segments  : list of dicts with label / start / end / frame indices
    boundaries: list of dicts with time / transition string
    """
    if len(labels) == 0:
        return [], []

    segments   = []
    boundaries = []
    start_f    = 0
    cur_lbl    = labels[0]

    for i in range(1, len(labels)):
        if labels[i] != cur_lbl:
            segments.append({
                'label':       cur_lbl,
                'start':       float(frame_times[start_f]),
                'end':         float(frame_times[i - 1]),
                'start_frame': int(start_f),
                'end_frame':   int(i - 1),
            })
            boundaries.append({
                'time':       float(frame_times[i]),
                'transition': f"{cur_lbl} → {labels[i]}",
            })
            start_f = i
            cur_lbl = labels[i]

    segments.append({
        'label':       cur_lbl,
        'start':       float(frame_times[start_f]),
        'end':         float(frame_times[-1]),
        'start_frame': int(start_f),
        'end_frame':   int(len(labels) - 1),
    })
    return segments, boundaries


# ─── Visualisation ────────────────────────────────────────────────────────────

SEG_COLORS = {'voiced': 'green', 'unvoiced': 'orange', 'silence': '#cc0000'}


def plot_voiced_unvoiced(signal: np.ndarray,
                          sample_rate: int,
                          results: dict,
                          segments: list,
                          output_dir: str = './q1_outputs',
                          stem: str = 'audio') -> None:
    os.makedirs(output_dir, exist_ok=True)
    t_sig  = np.linspace(0, len(signal) / sample_rate, len(signal))
    ft     = results['frame_times']

    fig, axes = plt.subplots(5, 1, figsize=(14, 14), sharex=True)

    # 1 – Waveform + segment shading
    ax = axes[0]
    ax.plot(t_sig, signal, color='steelblue', lw=0.4)
    for seg in segments:
        ax.axvspan(seg['start'], seg['end'],
                   alpha=0.25, color=SEG_COLORS[seg['label']])
    patches = [mpatches.Patch(color=c, label=l)
               for l, c in SEG_COLORS.items()]
    ax.legend(handles=patches, loc='upper right', fontsize=8)
    ax.set_ylabel('Amplitude')
    ax.set_title('Waveform with V / UV / Silence Segments')

    # 2 – Frame energy
    axes[1].plot(ft, results['energy_db'], color='purple', lw=0.8)
    axes[1].axhline(-40, color='gray', lw=0.8, ls='--', label='silence thresh')
    axes[1].set_ylabel('Energy (dB)'); axes[1].set_title('Frame Energy')
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

    # 3 – Zero crossing rate
    axes[2].plot(ft, results['zcr'], color='brown', lw=0.8)
    axes[2].axhline(0.15, color='gray', lw=0.8, ls='--', label='ZCR thresh')
    axes[2].set_ylabel('ZCR'); axes[2].set_title('Zero Crossing Rate')
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3)

    # 4 – Pitch (F0)
    vm = results['labels'] == 'voiced'
    axes[3].scatter(ft[vm],  results['pitch_hz'][vm],  s=2, c='green',
                    label='voiced frames')
    axes[3].scatter(ft[~vm], np.zeros(np.sum(~vm)), s=1, c='gray', alpha=0.3)
    axes[3].set_ylabel('F0 (Hz)'); axes[3].set_title('Pitch from Cepstrum Peak')
    axes[3].set_ylim([0, 500]); axes[3].legend(fontsize=8)
    axes[3].grid(True, alpha=0.3)

    # 5 – Cepstrum heatmap (low quefrency)
    cep_disp = results['cepstra'][:, :120]
    axes[4].imshow(cep_disp.T, aspect='auto', origin='lower',
                   extent=[ft[0], ft[-1], 0, 120],
                   cmap='RdBu_r', vmin=-0.15, vmax=0.15)
    axes[4].axhline(int(1.5 * sample_rate / 1000),
                    color='yellow', lw=1, ls='--',
                    label='low-q boundary (~1.5 ms)')
    axes[4].axhline(int(2.5 * sample_rate / 1000),
                    color='cyan', lw=1, ls='--',
                    label='high-q start (~2.5 ms)')
    axes[4].set_xlabel('Time (s)')
    axes[4].set_ylabel('Quefrency bin')
    axes[4].set_title('Cepstrum  (yellow=vocal-tract boundary | cyan=pitch region start)')
    axes[4].legend(fontsize=7, loc='upper right')

    plt.tight_layout()
    out = os.path.join(output_dir, 'voiced_unvoiced.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description='Voiced/Unvoiced/Silence Boundary Detection')
    p.add_argument("audio", nargs="?", default="q1/audio/sample.wav")
    p.add_argument('--frame_size',         type=float, default=0.025)
    p.add_argument('--frame_stride',       type=float, default=0.010)
    p.add_argument('--nfft',               type=int,   default=512)
    p.add_argument('--voiced_thresh',      type=float, default=0.30,
                   help='Normalised pitch-strength threshold')
    p.add_argument('--energy_thresh_db',   type=float, default=-40.0)
    p.add_argument('--zcr_thresh',         type=float, default=0.15)
    p.add_argument('--smooth',             type=int,   default=5,
                   help='Median-filter kernel size for label smoothing')
    p.add_argument('--output_dir',         default='./q1_outputs')
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.audio))[0]

    signal, sr = sf.read(args.audio)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    print(f"Loaded {args.audio}  |  SR={sr}  |  {len(signal)/sr:.2f}s")

    results = classify_voiced_unvoiced(
        signal, sr,
        frame_size=args.frame_size,
        frame_stride=args.frame_stride,
        NFFT=args.nfft,
        voiced_threshold=args.voiced_thresh,
        energy_threshold_db=args.energy_thresh_db,
        zcr_threshold=args.zcr_thresh,
        smooth_window=args.smooth,
    )

    segments, boundaries = detect_boundaries(
        results['labels'], results['frame_times'])

    # Summary
    unique, counts = np.unique(results['labels'], return_counts=True)
    total = len(results['labels'])
    print("\nClassification Summary:")
    for u, c in zip(unique, counts):
        print(f"  {u:10s}: {c:5d} frames  ({100*c/total:.1f}%)")
    print(f"\n{len(segments)} segments  |  {len(boundaries)} boundaries")

    # Save JSON
    out_json = os.path.join(args.output_dir, 'segments.json')
    with open(out_json, 'w') as f:
        json.dump({'segments': segments, 'boundaries': boundaries}, f, indent=2)
    print(f"Segments → {out_json}")

    # Plot
    plot_voiced_unvoiced(signal, sr, results, segments, args.output_dir, stem)


if __name__ == '__main__':
    main()
