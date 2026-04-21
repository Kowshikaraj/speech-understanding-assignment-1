import numpy as np
import scipy.io.wavfile as wav
import os

def change_pitch(signal, factor=1.2):
    """Simple pitch shift by resampling"""
    indices = np.round(np.arange(0, len(signal), factor))
    indices = indices[indices < len(signal)].astype(int)
    return signal[indices]

def privacy_transform(input_file, output_file):
    sr, audio = wav.read(input_file)

    # normalize
    audio = audio.astype(np.float32)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)

    # apply pitch shift (simulate gender change)
    transformed = change_pitch(audio, factor=1.15)

    # pad to original length
    if len(transformed) < len(audio):
        pad = len(audio) - len(transformed)
        transformed = np.pad(transformed, (0, pad))

    transformed = transformed[:len(audio)]

    # convert back to int16
    transformed = (transformed * 32767).astype(np.int16)

    wav.write(output_file, sr, transformed)
    print("Saved privacy-preserved audio:", output_file)

if __name__ == "__main__":
    os.makedirs("q3/examples", exist_ok=True)

    input_audio = "q2/data/male_speaker/sample2.wav"
    output_audio = "q3/examples/modified.wav"

    privacy_transform(input_audio, output_audio)