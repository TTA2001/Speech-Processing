import sounddevice as sd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import resample

# Phrase and duration
phrase = "Introduction to Speech Processing"
duration = 4

fs_high = 44100
print(f"\nRecording once at {fs_high} Hz... Please say: '{phrase}'")
recording = sd.rec(int(duration * fs_high), samplerate=fs_high, channels=1, dtype='float32')
sd.wait()

sampling_rates = [2000, 4000, 8000, 16000, 44100]

for fs in sampling_rates:
    if fs == fs_high:
        rec_fs = recording
    else:
        num_samples = int(len(recording) * fs / fs_high)
        rec_fs = resample(recording, num_samples)

    time_axis = np.linspace(0, duration, len(rec_fs))

    print("\n===================================")
    print(f" Stats for {fs} Hz ")
    print("===================================")
    print(f"Sampling Frequency: {fs} Hz")
    print(f"Number of Samples: {len(rec_fs)}")
    print(f"Duration: {len(rec_fs)/fs:.2f} seconds")
    print(f"Amplitude Range: {rec_fs.min():.4f} to {rec_fs.max():.4f}")
    print(f"Mean Amplitude: {rec_fs.mean():.4f}")
    print(f"Standard Deviation: {rec_fs.std():.4f}")

    plt.figure(figsize=(10, 4))
    plt.plot(time_axis, rec_fs, color='b')
    plt.title(f"Speech Waveform at {fs} Hz")
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
