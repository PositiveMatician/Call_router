import sys
import os
import time
import numpy as np

# Add parent directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tts import TTSProvider

"""
Test script to verify the TTS caching system.
Ensures that the second time a phrase is synthesized, it loads instantly from disk.
"""

def test_caching():
    print("\n--- Testing TTS Caching ---")
    provider = TTSProvider(engine_type="premade")
    text = "This is a cache test. I should be saved to disk."
    emotion = "HAPPY"
    
    # 1. First run (Should be slow/Synthesize)
    print("\n[Run 1] Synthesizing for the first time...")
    start_1 = time.time()
    audio_1 = provider.speak(text, emotion=emotion)
    end_1 = time.time()
    time_1 = end_1 - start_1
    print(f"Time taken: {time_1:.4f}s")
    
    # 2. Second run (Should be fast/Cache hit)
    print("\n[Run 2] Requesting the same text (expecting cache hit)...")
    start_2 = time.time()
    audio_2 = provider.speak(text, emotion=emotion)
    end_2 = time.time()
    time_2 = end_2 - start_2
    print(f"Time taken: {time_2:.4f}s")
    
    # Verification
    if time_2 < time_1 and time_2 < 0.1:
        print("\nSUCCESS: Cache hit detected!")
        print(f"Speedup: {time_1/time_2:.1f}x faster")
    else:
        print("\nFAILURE: Cache hit not detected or too slow.")
        
    if np.array_equal(audio_1, audio_2):
        print("SUCCESS: Audio data matches perfectly.")
    else:
        print("FAILURE: Audio data mismatch.")

if __name__ == "__main__":
    test_caching()

