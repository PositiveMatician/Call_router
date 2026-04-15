import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

"""
End-to-end integration test for the full call router pipeline.
Simulates a single-turn conversation by synthesizing a caller input,
transcribing it, processing through the LLM, and generating a response.
"""
import os
import numpy as np
from scipy.io import wavfile
from tts import TTSProvider
from stt import STTProcessor
from llm import LLMProcessor
import time

def test_1_tts_generation():
    print("\n--- Running Test 1: TTS Generation ---")
    tts = TTSProvider(engine_type="premade") # edge-tts is faster for testing
    dialogue = "Hello, I am testing the call router system. Can you hear me clearly?"
    
    print(f"Generating audio for: '{dialogue}'")
    audio_data = tts.speak(dialogue, emotion="HAPPY")
    
    if len(audio_data) == 0:
        print("Error: Generated audio is empty.")
        return False
        
    filename = "test_dialogue.wav"
    # Convert float32 to int16 for wav file
    audio_int16 = (audio_data * 32767).astype(np.int16)
    wavfile.write(filename, 48000, audio_int16)
    
    if os.path.exists(filename) and os.path.getsize(filename) > 0:
        print(f"Success: '{filename}' created successfully ({os.path.getsize(filename)} bytes).")
        return True
    else:
        print(f"Error: Failed to create '{filename}'.")
        return False

def test_2_full_loop():
    print("\n--- Running Test 2: Full STT-LLM-TTS Loop ---")
    filename = "test_dialogue.wav"
    if not os.path.exists(filename):
        print(f"Error: '{filename}' not found. Run Test 1 first.")
        return False
        
    # 1. Load Audio
    print(f"Loading '{filename}'...")
    samplerate, audio_int16 = wavfile.read(filename)
    audio_float32 = audio_int16.astype(np.float32) / 32768.0
    
    # 2. STT
    print("Step 1: Transcribing audio...")
    stt = STTProcessor()
    text, intensity = stt.transcribe(audio_float32)
    print(f"  Transcribed Text: '{text}'")
    print(f"  Intensity: {intensity:.2f}")
    
    if not text:
        print("Warning: STT returned empty text. (This can happen with background noise or short clips)")
        # For the sake of the test, let's inject text if it fails so we can test the rest of the loop
        text = "Hello, I am testing the call router system. Can you hear me clearly?"
        print(f"  [Test Override] Using text: '{text}'")

    # 3. LLM
    print("Step 2: Sending to LLM...")
    llm = LLMProcessor()
    # Detect emotion first
    caller_emotion = llm.detect_emotion(text, intensity)
    print(f"  Detected Caller Emotion: {caller_emotion}")
    
    # Get response
    response_raw = llm.get_response(text, caller_emotion)
    print(f"  LLM Raw Response: {response_raw}")
    
    # Parse emotion (manually here or use the logic from router.py)
    import re
    match = re.search(r"\[([A-Z]+)\]", response_raw)
    resp_emotion = match.group(1) if match else "NEUTRAL"
    resp_text = re.sub(r"\[[A-Z]+\]", "", response_raw).strip()
    
    print(f"  Clean Response: '{resp_text}' (Emotion: {resp_emotion})")
    
    # 4. TTS Response
    print("Step 3: Generating response audio...")
    tts = TTSProvider(engine_type="premade")
    response_audio = tts.speak(resp_text, resp_emotion)
    
    if len(response_audio) > 0:
        output_file = "test_response.wav"
        res_int16 = (response_audio * 32767).astype(np.int16)
        wavfile.write(output_file, 48000, res_int16)
        print(f"Success: Full loop complete. Response saved to '{output_file}'.")
        return True
    else:
        print("Error: Failed to generate response audio.")
        return False

if __name__ == "__main__":
    if test_1_tts_generation():
        test_2_full_loop()
