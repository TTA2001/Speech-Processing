import sounddevice as sd
from scipy.io.wavfile import write
import os

fs = 16000  # Sampling rate
duration = 2  # seconds, adjust depending on your word
word = "yeah"
fullname = "TranThienAn"

index = 0
while os.path.exists(f"{word}_{index}_{fullname}.wav"):
    index += 1

print(f"Recording '{word}' attempt {index}...")
recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
sd.wait()
filename = f"{word}_{index}_{fullname}.wav"
write(filename, fs, recording)
print(f"Saved as {filename}")