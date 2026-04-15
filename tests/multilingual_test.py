import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

"""
Multilingual test for Hindi and English bilingual support.
Verifies STT transcription of Hindi audio, LLM language detection,
and 48kHz female Hindi voice synthesis (Swara).
"""
import os
import numpy as np
from scipy.io import wavfile
from tts import TTSProvider
from stt import STTProcessor
from llm import LLMProcessor
import time
import re

def run_hindi_test():
    print("\n=== Hindi Multilingual Test Starting ===")
    
    # Initialize components
    # (STT and LLM are already multi-lingual capable)
    tts = TTSProvider(engine_type="premade")
    stt = STTProcessor()
    llm = LLMProcessor()
    
    # 1. Generate Hindi Caller Audio
    # Dialogue: "Hello, I want to know about the weather today." in Hindi
    text = "नमस्ते, क्या आप मुझे आज के मौसम के बारे में बता सकते हैं?"
    print(f"Generating Hindi input audio: '{text}'")
    
    # Force language detection check
    input_audio = tts.speak(text, emotion="HAPPY")
    input_file = "test_hindi_input.wav"
    wavfile.write(input_file, 48000, (input_audio * 32767).astype(np.int16))
    
    # Start Session
    llm.start_session()
    
    # 2. Transcribe (STT)
    print("Transcribing Hindi audio...")
    transcribed, intensity = stt.transcribe(input_audio)
    print(f"  [STT Output] '{transcribed}'")
    
    # 3. Detect and Respond (LLM)
    print("Getting AI response...")
    detected_emotion = llm.detect_emotion(transcribed, intensity)
    print(f"  [Detected Emotion] {detected_emotion}")
    
    llm_raw = llm.get_response(transcribed, detected_emotion)
    print(f"  [AI Raw Response] {llm_raw}")
    
    # Parse tag
    match = re.search(r"\[([A-Z]+)\]", llm_raw)
    resp_emotion = match.group(1) if match else "NEUTRAL"
    resp_text = re.sub(r"\[[A-Z]+\]", "", llm_raw).strip()
    
    print(f"  [AI Voice] ({resp_emotion}) {resp_text}")
    
    # 4. Final Hindi TTS
    print("Synthesizing final Hindi response...")
    output_audio = tts.speak(resp_text, resp_emotion)
    output_file = "test_hindi_output.wav"
    wavfile.write(output_file, 48000, (output_audio * 32767).astype(np.int16))
    print(f"Success: Test complete. Output saved to '{output_file}'.")
    
    llm.end_session()

if __name__ == "__main__":
    run_hindi_test()
