#!/usr/bin/env python3
"""
Phonetic Mapping with Wav2Vec2 Forced Alignment
=============================================================
1. Runs manual V/UV segmentation (voiced_unvoiced.py)
2. Aligns audio to phones using torchaudio MMS_FA pipeline
   (falls back to CTC greedy decode if MMS_FA unavailable)
3. Maps each manual segment → most-overlapping phone
4. Computes RMSE and MAE between manual and model boundaries
5. Produces phonetic_alignment.png and phonetic_mapping_results.json
"""

import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import soundfile as sf
import torch

from voiced_unvoiced import classify_voiced_unvoiced, detect_boundaries


# ─── Phone voicing lookup ─────────────────────────────────────────────────────

VOICED_PHONES = {
    # vowels / sonorants
    'a', 'e', 'i', 'o', 'u',
    'ah', 'ae', 'ay', 'aw', 'ao', 'aa', 'eh', 'ey',
    'ih', 'iy', 'ow', 'oy', 'uh', 'uw', 'er',
    'm', 'n', 'ng', 'l', 'r', 'w', 'y',
    # voiced obstruents
    'b', 'd', 'g', 'v', 'z', 'zh', 'dh',
    # arpabet variants
    'B', 'D', 'G', 'V', 'Z', 'ZH', 'DH',
    'M', 'N', 'NG', 'L', 'R', 'W', 'Y',
    'AH', 'AE', 'AY', 'AW', 'AO', 'AA',
    'EH', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW', 'ER',
}


def is_voiced_phone(phone: str) -> bool:
    return phone.strip().upper() in {p.upper() for p in VOICED_PHONES}


# ─── Phone segment dataclass ──────────────────────────────────────────────────

@dataclass
class PhoneSegment:
    phone:      str
    start_time: float
    end_time:   float
    is_voiced:  bool


# ─── Resampling helper (pure numpy, no librosa dependency) ───────────────────

def resample_signal(signal: np.ndarray,
                    orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return signal
    num_out = int(len(signal) * target_sr / orig_sr)
    return np.interp(
        np.linspace(0, len(signal) - 1, num_out),
        np.arange(len(signal)), signal
    )


# ─── ASR transcript (greedy Wav2Vec2) ────────────────────────────────────────

def get_asr_transcript(signal_16k: np.ndarray) -> str:
    """Greedy-decode transcript via facebook/wav2vec2-base-960h."""
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    model     = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")
    model.eval()
    inputs = processor(signal_16k.astype(np.float32),
                       sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(ids)[0]


# ─── CTC greedy alignment (fallback) ─────────────────────────────────────────

def align_ctc_fallback(signal: np.ndarray,
                        sample_rate: int) -> List[PhoneSegment]:
    """
    Use Wav2Vec2 CTC logits for approximate phone-level alignment.
    Each unique CTC output token is treated as a phone segment.
    """
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    TARGET_SR = 16000
    sig16 = resample_signal(signal, sample_rate, TARGET_SR).astype(np.float32)

    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    model     = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")
    model.eval()

    inputs = processor(sig16, sampling_rate=TARGET_SR,
                        return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits

    pred_ids    = torch.argmax(logits, dim=-1)[0].cpu().numpy()
    vocab       = processor.tokenizer.get_vocab()
    inv_vocab   = {v: k for k, v in vocab.items()}
    pad_id      = processor.tokenizer.pad_token_id
    hop_sec     = len(sig16) / TARGET_SR / len(pred_ids)

    segments = []
    prev_id  = -1
    start_f  = 0

    for i, pid in enumerate(pred_ids):
        if pid != prev_id:
            if prev_id not in (-1, pad_id):
                ch = inv_vocab.get(int(prev_id), '')
                if ch and ch not in ('[PAD]', '<pad>'):
                    segments.append(PhoneSegment(
                        phone=ch,
                        start_time=start_f * hop_sec,
                        end_time=i * hop_sec,
                        is_voiced=is_voiced_phone(ch),
                    ))
            start_f = i
            prev_id = pid

    # Last segment
    if prev_id not in (-1, pad_id):
        ch = inv_vocab.get(int(prev_id), '')
        if ch and ch not in ('[PAD]', '<pad>'):
            segments.append(PhoneSegment(
                phone=ch,
                start_time=start_f * hop_sec,
                end_time=len(pred_ids) * hop_sec,
                is_voiced=is_voiced_phone(ch),
            ))
    return segments


# ─── MMS forced alignment ─────────────────────────────────────────────────────

def align_mms_fa(audio_path: str,
                  transcript: Optional[str] = None) -> List[PhoneSegment]:
    """
    Use torchaudio MMS_FA pipeline for phone-level forced alignment.
    Falls back to CTC greedy decode if unavailable.
    """
    try:
        import torchaudio
        bundle   = torchaudio.pipelines.MMS_FA
        model    = bundle.get_model()
        labels   = bundle.get_labels()
        device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model    = model.to(device).eval()

        waveform, sr = torchaudio.load(audio_path)
        if sr != bundle.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform, sr, bundle.sample_rate)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(0, keepdim=True)

        if transcript is None:
            sig16 = waveform[0].numpy()
            transcript = get_asr_transcript(sig16)
        print(f"  Transcript: {transcript!r}")

        tokenizer = bundle.get_tokenizer()
        aligner   = bundle.get_aligner()

        with torch.inference_mode():
            emission, _ = model(waveform.to(device))

        words      = transcript.upper().split()
        tokens     = tokenizer(words)
        token_spans = aligner(emission[0], tokens)

        hop = waveform.shape[-1] / emission.shape[1] / bundle.sample_rate
        segs = []
        for span in token_spans:
            lbl = labels[span.token] if hasattr(span, 'token') else '?'
            segs.append(PhoneSegment(
                phone=lbl,
                start_time=span.start * hop,
                end_time=span.end * hop,
                is_voiced=is_voiced_phone(lbl),
            ))
        return segs

    except Exception as exc:
        print(f"  MMS_FA unavailable ({exc}). Using CTC fallback.")
        signal, sr = sf.read(audio_path)
        if signal.ndim > 1:
            signal = signal.mean(axis=1)
        return align_ctc_fallback(signal, sr)


# ─── RMSE / MAE between boundary sets ────────────────────────────────────────

def compute_rmse_boundaries(manual_boundaries: list,
                              model_segs: List[PhoneSegment]) -> dict:
    """
    For each manual boundary find the nearest model boundary.
    Returns dict with rmse, mae, and matched_pairs.
    """
    model_times  = sorted({s.start_time for s in model_segs[1:]}
                          | {model_segs[-1].end_time}) if model_segs else []
    manual_times = [b['time'] for b in manual_boundaries]

    if not manual_times or not model_times:
        return {'rmse': float('nan'), 'mae': float('nan'),
                'n_manual': len(manual_times),
                'n_model':  len(model_times),
                'matched_pairs': []}

    model_arr = np.array(model_times)
    errors, matched = [], []
    for mt in manual_times:
        diffs     = np.abs(model_arr - mt)
        best_i    = int(np.argmin(diffs))
        err       = float(diffs[best_i])
        errors.append(err)
        matched.append({'manual': mt,
                        'model':  float(model_times[best_i]),
                        'error':  err})

    errors = np.array(errors)
    return {
        'rmse':          float(np.sqrt(np.mean(errors ** 2))),
        'mae':           float(np.mean(errors)),
        'n_manual':      len(manual_times),
        'n_model':       len(model_times),
        'matched_pairs': matched,
        'all_errors':    errors.tolist(),
    }


# ─── Map manual segments → phones ────────────────────────────────────────────

def map_segments_to_phones(manual_segs: list,
                            model_segs: List[PhoneSegment]) -> list:
    """Assign the best-overlapping phone label to each manual segment."""
    mappings = []
    for seg in manual_segs:
        s0, s1 = seg['start'], seg['end']
        best_phone, best_ov = '<UNK>', 0.0
        for ps in model_segs:
            ov = max(0.0, min(s1, ps.end_time) - max(s0, ps.start_time))
            if ov > best_ov:
                best_ov, best_phone = ov, ps.phone
        cov = best_ov / max(s1 - s0, 1e-6)
        mappings.append({
            'manual_label':   seg['label'],
            'start':          s0,
            'end':            s1,
            'mapped_phone':   best_phone,
            'phone_is_voiced': is_voiced_phone(best_phone),
            'overlap_frac':   round(cov, 3),
        })
    return mappings


# ─── Visualisation ────────────────────────────────────────────────────────────

SEG_COL = {'voiced': 'green', 'unvoiced': 'orange', 'silence': '#cc0000'}


def plot_alignment(signal: np.ndarray,
                   sample_rate: int,
                   manual_segs: list,
                   model_segs: List[PhoneSegment],
                   rmse_res: dict,
                   output_dir: str,
                   stem: str = 'audio') -> None:
    os.makedirs(output_dir, exist_ok=True)
    t = np.linspace(0, len(signal) / sample_rate, len(signal))

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Row 1 – manual segments
    ax1.plot(t, signal, color='steelblue', lw=0.4)
    for seg in manual_segs:
        ax1.axvspan(seg['start'], seg['end'],
                    alpha=0.2, color=SEG_COL.get(seg['label'], 'gray'))
    for b in [s['start'] for s in manual_segs[1:]]:
        ax1.axvline(b, color='navy', lw=1.2, ls='--', alpha=0.7)
    patches = [mpatches.Patch(color=c, label=l) for l, c in SEG_COL.items()]
    ax1.legend(handles=patches, fontsize=7, loc='upper right')
    ax1.set_title('Manual V/UV Segments (navy dashes = manual boundaries)')
    ax1.set_ylabel('Amplitude')

    # Row 2 – Wav2Vec2 phone alignment
    ax2.plot(t, signal, color='steelblue', lw=0.4, alpha=0.45)
    sig_max = np.max(np.abs(signal)) or 1.0
    for ps in model_segs:
        col = 'green' if ps.is_voiced else 'orange'
        ax2.axvspan(ps.start_time, ps.end_time, alpha=0.15, color=col)
        mid = (ps.start_time + ps.end_time) / 2
        ax2.text(mid, 0.7 * sig_max, ps.phone,
                 fontsize=6, ha='center', va='bottom', rotation=60,
                 color='darkred')
        ax2.axvline(ps.start_time, color='red', lw=0.4, alpha=0.5)
    ax2.set_title('Wav2Vec2 Phone Alignment  (red ticks = model boundaries)')
    ax2.set_ylabel('Amplitude')

    # Row 3 – boundary error
    ax3.set_title(
        f'Boundary Alignment Error   RMSE={rmse_res["rmse"]:.4f}s  '
        f'MAE={rmse_res["mae"]:.4f}s  '
        f'(n_manual={rmse_res["n_manual"]}  n_model={rmse_res["n_model"]})')
    for mp in rmse_res.get('matched_pairs', []):
        ax3.annotate('', xy=(mp['model'], 0), xytext=(mp['manual'], 0),
                     arrowprops=dict(arrowstyle='<->', color='gray', lw=1))
        ax3.scatter([mp['manual']], [0], color='navy', s=35, zorder=5)
        ax3.scatter([mp['model']],  [0], color='red',  s=35, zorder=5)
    ax3.set_xlabel('Time (s)'); ax3.set_yticks([])
    leg = [mpatches.Patch(color='navy', label='Manual boundary'),
           mpatches.Patch(color='red',  label='Model boundary')]
    ax3.legend(handles=leg, fontsize=8)

    plt.tight_layout()
    out = os.path.join(output_dir, 'phonetic_alignment.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description='Phonetic Mapping with Wav2Vec2')
    p.add_argument("audio", nargs="?", default="q1/audio/sample.wav")
    p.add_argument('--transcript',    default=None,
                   help='Known transcript (optional; auto-ASR if omitted)')
    p.add_argument('--segments_json', default=None,
                   help='Pre-computed segments.json from voiced_unvoiced.py')
    p.add_argument('--output_dir',    default='./q1_outputs')
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.audio))[0]

    signal, sr = sf.read(args.audio)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)

    # ── Manual V/UV segmentation ──────────────────────────────────────────
    if args.segments_json and os.path.exists(args.segments_json):
        with open(args.segments_json) as f:
            seg_data = json.load(f)
        manual_segs       = seg_data['segments']
        manual_boundaries = seg_data['boundaries']
        print(f"Loaded {len(manual_segs)} manual segments from "
              f"{args.segments_json}")
    else:
        print("Running manual V/UV detection …")
        res = classify_voiced_unvoiced(signal, sr)
        manual_segs, manual_boundaries = detect_boundaries(
            res['labels'], res['frame_times'])
        # persist
        tmp_json = os.path.join(args.output_dir, 'segments.json')
        with open(tmp_json, 'w') as f:
            json.dump({'segments': manual_segs,
                       'boundaries': manual_boundaries}, f, indent=2)

    # ── Wav2Vec2 forced alignment ─────────────────────────────────────────
    print("Running Wav2Vec2 alignment …")
    model_segs = align_mms_fa(args.audio, args.transcript)
    print(f"  → {len(model_segs)} phone segments")

    # ── RMSE ─────────────────────────────────────────────────────────────
    rmse_res = compute_rmse_boundaries(manual_boundaries, model_segs)
    print(f"\nRMSE = {rmse_res['rmse']:.4f}s  |  "
          f"MAE = {rmse_res['mae']:.4f}s  |  "
          f"manual boundaries = {rmse_res['n_manual']}  |  "
          f"model boundaries = {rmse_res['n_model']}")

    # ── Mapping ───────────────────────────────────────────────────────────
    mappings = map_segments_to_phones(manual_segs, model_segs)

    print("\nSegment → Phone Mapping (first 20 rows):")
    header = f"{'Manual':10s}  {'Start':6s}  {'End':6s}  {'Phone':8s}  {'Cov':5s}"
    print(header); print("-" * len(header))
    for m in mappings[:20]:
        print(f"{m['manual_label']:10s}  {m['start']:6.3f}  "
              f"{m['end']:6.3f}  {m['mapped_phone']:8s}  "
              f"{m['overlap_frac']:.3f}")

    # ── Save ──────────────────────────────────────────────────────────────
    out = {
        'rmse_seconds': rmse_res['rmse'],
        'mae_seconds':  rmse_res['mae'],
        'n_manual_boundaries': rmse_res['n_manual'],
        'n_model_boundaries':  rmse_res['n_model'],
        'matched_pairs': rmse_res.get('matched_pairs', []),
        'segment_mappings': mappings,
    }
    out_path = os.path.join(args.output_dir, 'phonetic_mapping_results.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults → {out_path}")

    # ── Plot ──────────────────────────────────────────────────────────────
    plot_alignment(signal, sr, manual_segs, model_segs, rmse_res,
                   args.output_dir, stem)


if __name__ == '__main__':
    main()
