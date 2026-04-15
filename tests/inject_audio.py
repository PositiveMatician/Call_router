import sys
import os
import argparse
import datetime
import numpy as np

"""
Utility script to inject AI-generated audio into an active call.
Takes text as input, generates 48kHz audio with EdgeTTS, 
saves a log to logs/audio/, and plays it to Device Index 8.
"""
import sounddevice as sd
from scipy.io import wavfile

# Add parent directory to sys.path so we can import core modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tts import TTSProvider

# Constants from router
DEVICE_INDEX = 8
DEFAULT_SAMPLE_RATE = 48000
LOG_AUDIO_DIR = os.path.join(os.path.dirname(__file__), "..", "logs", "audio")

def inject_audio(text, emotion="NEUTRAL"):
    """Generates audio from text, saves it, and plays it to the device."""
    print(f"--- Injecting Audio ---")
    print(f"Text: '{text}'")
    print(f"Emotion: {emotion}")
    
    # Initialize TTS
    tts = TTSProvider(engine_type="premade", sample_rate=DEFAULT_SAMPLE_RATE)
    
    # 1. Synthesize
    print("Generating audio...")
    audio_data = tts.speak(text, emotion=emotion)
    
    if len(audio_data) == 0:
        print("Error: Generated audio is empty.")
        return
        
    # 2. Save to logs/audio
    if not os.path.exists(LOG_AUDIO_DIR):
        os.makedirs(LOG_AUDIO_DIR)
        
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(LOG_AUDIO_DIR, f"injected_{timestamp}.wav")
    
    # Convert float32 to int16 for wav file
    audio_int16 = (audio_data * 32767).astype(np.int16)
    wavfile.write(filename, DEFAULT_SAMPLE_RATE, audio_int16)
    print(f"Saved audio to: {filename}")
    
    # 3. Play to device 8
    print(f"Playing to Device Index {DEVICE_INDEX}...")
    try:
        sd.play(audio_int16, samplerate=DEFAULT_SAMPLE_RATE, device=DEVICE_INDEX)
        sd.wait()
        print("Done.")
    except Exception as e:
        print(f"Error playing to device: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inject audio into a call from text.")
    parser.add_argument("--text", type=str, required=True, help="Text to convert and inject.")
    parser.add_argument("--emotion", type=str, default="NEUTRAL", help="Emotion for the TTS.")
    
    args = parser.parse_args()
    inject_audio(args.text, args.emotion)


