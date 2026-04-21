import numpy as np
import matplotlib.pyplot as plt
import scipy.io.wavfile as wav

# load audio
audio_path = "q1/audio/sample.wav"
sr, signal = wav.read(audio_path)

# convert to mono if stereo
if len(signal.shape) == 2:
    signal = signal.mean(axis=1)

signal = signal.astype(float)

# take small segment
segment = signal[:2048]

windows = {
    "Rectangular": np.ones(len(segment)),
    "Hamming": np.hamming(len(segment)),
    "Hanning": np.hanning(len(segment))
}

results = {}

plt.figure(figsize=(10,6))

for name, window in windows.items():
    windowed = segment * window
    spectrum = np.abs(np.fft.fft(windowed))
    
    peak = np.max(spectrum)
    leakage = np.sum(spectrum) - peak
    snr = 10 * np.log10(peak / (leakage + 1e-9))
    
    results[name] = (leakage, snr)
    
    plt.plot(spectrum, label=name)

plt.legend()
plt.title("Spectral Leakage Comparison")
plt.xlabel("Frequency Bin")
plt.ylabel("Magnitude")
plt.show()

print("\nWindow\t\tLeakage\t\tSNR")
for k, v in results.items():
    print(f"{k}\t{v[0]:.2f}\t{v[1]:.2f}")