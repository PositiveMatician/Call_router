import sys
import os
import numpy as np
import scipy.io.wavfile as wav

# Add parent directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tts import TTSProvider

"""
Test script to verify the offline Piper TTS engine.
Generates a local speech sample using the 'amy-medium' model 
and saves it as a 48kHz WAV file.
"""

def test_piper():
    print("\n--- Testing Offline Piper TTS ---")
    
    # Initialize with engine_type="local" (or anything other than "premade")
    provider = TTSProvider(engine_type="local", sample_rate=48000)
    
    text = "Hello! This is a test of the offline piper text to speech engine. No internet required."
    output_file = "test_piper_output.wav"
    
    print(f"Synthesizing: '{text}'")
    try:
        audio = provider.speak(text)
        
        if len(audio) > 0:
            print(f"Successfully generated {len(audio)} samples.")
            # Convert to int16 for saving
            audio_int16 = (audio * 32767).astype(np.int16)
            wav.write(output_file, 48000, audio_int16)
            print(f"Saved to: {output_file}")
            
            # Check if file exists and has size
            if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
                print("SUCCESS: Piper output verified.")
            else:
                print("FAILURE: Output file is empty or missing.")
        else:
            print("FAILURE: No audio data generated. Check if assets/piper/piper exists.")
            
    except Exception as e:
        print(f"ERROR during Piper synthesis: {e}")

if __name__ == "__main__":
    test_piper()
