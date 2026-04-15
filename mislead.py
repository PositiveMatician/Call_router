import threading
import time
import random
import numpy as np
import sounddevice as sd
import os
import sys

# Add parent directory to sys.path so we can import core modules
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from tts import TTSProvider

"""
Latency masking module (Mislead).
Plays background fillers (thinking sounds) while the system is processing.
Supports English/Hindi friendly sounds and smooth transitions.
"""

FILLERS = [
    "hmmmm", 
    "uh huh", 
    "okay", 
    "han",      # Hindi: 'Yes/Yeah'
    "achha",    # Hindi: 'I see / Okay'
    "right",
    "see"
]

class FillerManager:
    def __init__(self, device_index=8, sample_rate=48000):
        self.device_index = device_index
        self.sample_rate = sample_rate
        self.stop_event = threading.Event()
        self.thread = None
        self.tts = TTSProvider(engine_type="premade", sample_rate=sample_rate)
        print("[Mislead] FillerManager initialized.")

    def _play_random_filler(self):
        """Randomly selects a filler and plays it."""
        phrase = random.choice(FILLERS)
        # We use a neutral/soft emotion for fillers
        audio = self.tts.speak(phrase, emotion="NEUTRAL")
        
        if len(audio) > 0 and not self.stop_event.is_set():
            # Play audio to the device
            # We use a non-blocking play so we can check stop_event
            sd.play(audio, self.sample_rate, device=self.device_index)
            
            # Wait for it to finish or for stop event
            # Divide duration into small chunks for responsiveness
            duration = len(audio) / self.sample_rate
            elapsed = 0
            while elapsed < duration and not self.stop_event.is_set():
                time.sleep(0.1)
                elapsed += 0.1
            
            if self.stop_event.is_set():
                # Fade out by stopping immediately (sounddevice stop)
                sd.stop()

    def _loop(self):
        """Main loop for the background filler thread."""
        while not self.stop_event.is_set():
            self._play_random_filler()
            # Wait a bit between fillers so it doesn't sound robotic
            gap = random.uniform(0.5, 1.5)
            elapsed = 0
            while elapsed < gap and not self.stop_event.is_set():
                time.sleep(0.1)
                elapsed += 0.1

    def start(self):
        """Starts the background filler thread."""
        if self.thread and self.thread.is_alive():
            return
            
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        print("[Mislead] Background filler started.")

    def stop(self):
        """Stops the background filler thread immediately."""
        self.stop_event.set()
        sd.stop() # Instant stop to allow real response to take over
        if self.thread:
            self.thread.join(timeout=1.0)
        print("[Mislead] Background filler stopped.")

if __name__ == "__main__":
    # Test script
    manager = FillerManager(device_index=8)
    manager.start()
    time.sleep(5)
    manager.stop()
