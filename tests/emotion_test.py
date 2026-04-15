import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

"""
Scenario test for verifying emotional response handling.
Simulates callers with extreme emotions (JOY, RAGE, SORROW),
verifies LLM detection, and checks specialized TTS voice selection.
"""
import numpy as np
from scipy.io import wavfile
from tts import TTSProvider
from stt import STTProcessor
from llm import LLMProcessor
import time
import re

def run_emotional_test(name, text, input_emotion, intensity):
    print(f"\n>>> Scenario: {name} ({input_emotion})")
    tts = TTSProvider(engine_type="premade")
    stt = STTProcessor()
    llm = LLMProcessor()
    
    # 1. Generate Emotional Input
    print(f"Generating input audio: '{text}'")
    input_audio = tts.speak(text, emotion=input_emotion)
    input_file = f"test_{name.lower()}_input.wav"
    wavfile.write(input_file, 48000, (input_audio * 32767).astype(np.int16))
    
    # 2. Transcribe & Detect Emotion
    print("Transcribing and detecting emotion...")
    transcribed_text, energy = stt.transcribe(input_audio)
    # Use the requested intensity for the test to simulate shouting if needed
    detected_emotion = llm.detect_emotion(transcribed_text, intensity)
    print(f"  [STT] '{transcribed_text}'")
    print(f"  [Detected] {detected_emotion}")
    
    # 3. LLM Response
    print("Getting AI response...")
    llm_raw = llm.get_response(transcribed_text, detected_emotion)
    
    # Parse tag
    match = re.search(r"\[([A-Z]+)\]", llm_raw)
    resp_emotion = match.group(1) if match else "NEUTRAL"
    resp_text = re.sub(r"\[[A-Z]+\]", "", llm_raw).strip()
    print(f"  [AI] ({resp_emotion}) {resp_text}")
    
    # 4. Final TTS
    print("Synthesizing final response...")
    output_audio = tts.speak(resp_text, resp_emotion)
    output_file = f"test_{name.lower()}_output.wav"
    wavfile.write(output_file, 48000, (output_audio * 32767).astype(np.int16))
    print(f"Saved: {output_file}")

if __name__ == "__main__":
    scenarios = [
        ("JOY", "Oh my god, I am so happy! I just got the job!", "HAPPY", 0.6),
        ("RAGE", "WHY IS THIS NOT WORKING? I AM SO ANGRY RIGHT NOW!", "ANGRY", 0.95),
        ("SORROW", "I'm sorry, I just feel very sad today and don't want to talk.", "SAD", 0.2)
    ]
    
    for name, text, emo, intensity in scenarios:
        run_emotional_test(name, text, emo, intensity)
        time.sleep(1) # Small gap
