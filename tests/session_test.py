import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

"""
Multi-turn session test to verify persistent context and call logging.
Simulates a 3-turn interactive conversation and checks if the LLM
maintains state and if a final summary log is correctly generated.
"""
import os
import numpy as np
from scipy.io import wavfile
from tts import TTSProvider
from stt import STTProcessor
from llm import LLMProcessor
import time
import re

def run_multi_turn_test():
    print("\n=== Multi-Turn Session Test Starting ===")
    
    # Initialize components
    tts = TTSProvider(engine_type="premade")
    stt = STTProcessor()
    llm = LLMProcessor()
    
    # Conversations to simulate
    turns = [
        "Hi there! Is it a good time to talk about the project?",
        "Oh, I see. I'll be quick then! I just need to know the deadline for the physics submission.",
        "Got it, thanks! Sorry for disturbing your study session. Bye!"
    ]
    
    # Start LLM Session (Context tracking begins)
    llm.start_session()
    
    for i, text in enumerate(turns):
        print(f"\n[Turn {i+1}]")
        
        # 1. Generate Caller Audio (Simulating speech)
        print(f"  Caller: '{text}'")
        caller_audio = tts.speak(text, emotion="NEUTRAL")
        
        # 2. Transcribe (STT)
        transcribed, intensity = stt.transcribe(caller_audio)
        print(f"  [STT Output] '{transcribed}'")
        
        # 3. Get LLM Response (Maintains context)
        response_raw = llm.get_response(transcribed, intensity)
        
        # Parse emotion/tag
        match = re.search(r"\[([A-Z]+)\]", response_raw)
        resp_emotion = match.group(1) if match else "NEUTRAL"
        resp_text = re.sub(r"\[[A-Z]+\]", "", response_raw).strip()
        
        print(f"  [AI Response] ({resp_emotion}) {resp_text}")
        
        # 4. Handle TTS for response (Internal verification)
        tts.speak(resp_text, resp_emotion)
        
        time.sleep(1) # Simulated delay
    
    # End Session (Triggers summary and logging)
    print("\nEnding session and checking logs...")
    llm.end_session()
    
    # Verify log
    log_path = "logs/call_summaries.log"
    if os.path.exists(log_path):
        print(f"\n--- Latest Log Entry ({log_path}) ---")
        with open(log_path, 'r') as f:
            lines = f.readlines()
            # Print last 5 lines to see the new entry
            for line in lines[-10:]:
                print(line.strip())
    else:
        print("Error: Log file not found.")

if __name__ == "__main__":
    run_multi_turn_test()
