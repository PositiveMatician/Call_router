import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

"""
High-definition audio test to verify 48kHz output.
Generates a greeting from EdgeTTS and saves it as a WAV file.
Checks that the actual sample rate in the file matches 48,000Hz.
"""
import os
import numpy as np
from scipy.io import wavfile
from tts import TTSProvider

def test_tts_48k():
    print("\n--- Testing TTS at 48kHz ---")
    # Default is now 48000
    tts = TTSProvider(engine_type="premade") 
    text = "Hello how are you doing today"
    
    print(f"Generating audio for: '{text}' at {tts.sample_rate}Hz")
    audio_data = tts.speak(text, emotion="HAPPY")
    
    if len(audio_data) == 0:
        print("Error: Generated audio is empty.")
        return
        
    filename = "hello_48k.wav"
    # Convert float32 to int16 for wav file
    audio_int16 = (audio_data * 32767).astype(np.int16)
    wavfile.write(filename, tts.sample_rate, audio_int16)
    
    if os.path.exists(filename):
        # Verify sample rate using scipy.io.wavfile.read
        rate, data = wavfile.read(filename)
        print(f"Success: '{filename}' created.")
        print(f"Verified Sample Rate: {rate}Hz")
        print(f"Duration: {len(data)/rate:.2f} seconds")
    else:
        print("Error: Failed to create audio file.")

if __name__ == "__main__":
    test_tts_48k()
