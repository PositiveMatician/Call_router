"""
Hardware verification script for testing Bluetooth HFP audio link.
Records 5 seconds of audio from the caller and plays it back.
Used to confirm Device Index 8 and sample rate settings are correct.
"""
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import time

DEVICE_INDEX = 8
SAMPLE_RATE  = 48000
CHANNELS     = 1
RECORD_SECS  = 5

# Phase 1 — Record caller
print("Phase 1: Recording caller for 5 seconds...")
recording = sd.rec(
    frames=int(SAMPLE_RATE * RECORD_SECS),
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    dtype='int16',
    device=DEVICE_INDEX
)
sd.wait()
wav.write("caller_test.wav", SAMPLE_RATE, recording)
print("Done. Playing back in 2 seconds...")
time.sleep(2)

# Phase 2 — Play back to caller
print("Phase 2: Playing back to caller...")
rate, data = wav.read("caller_test.wav")
sd.play(data, samplerate=rate, device=DEVICE_INDEX)
sd.wait()
print("Done. Did caller hear it?")
