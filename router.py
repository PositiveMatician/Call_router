import os
import sys
import time
import queue
import numpy as np
import sounddevice as sd
import re

from stt import STTProcessor
from llm import LLMProcessor
from tts import TTSProvider

# Constants
DEVICE_INDEX = 8
SAMPLE_RATE = 48000
CHANNELS = 1
SILENCE_THRESHOLD = 0.05
SILENCE_DURATION = 1.2  # Seconds of silence to trigger response
CHUNK_DURATION = 0.1     # 100ms chunks
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

class CallRouter:
    def __init__(self, tts_type="premade"):
        self.stt = STTProcessor(model_size="base")
        self.llm = LLMProcessor()
        self.tts = TTSProvider(engine_type=tts_type)
        self.audio_queue = queue.Queue()
        self.is_running = False

    def audio_callback(self, indata, frames, time, status):
        if status:
            print(status, file=sys.stderr)
        self.audio_queue.put(indata.copy())

    def parse_llm_response(self, response):
        """Extracts emotion tag and clean text from LLM response."""
        # Matches tags like [HAPPY], [ANGRY], etc.
        match = re.search(r"\[([A-Z]+)\]", response)
        emotion = match.group(1) if match else "NEUTRAL"
        # Remove tag from text
        clean_text = re.sub(r"\[[A-Z]+\]", "", response).strip()
        return clean_text, emotion

    def run(self):
        print(f"--- Call Router AI Started ---")
        print(f"Using Device Index: {DEVICE_INDEX}")
        
        # Diagnostics
        try:
            info = sd.query_devices(DEVICE_INDEX)
            print(f"  Device Name: {info['name']}")
            print(f"  Max Input Channels: {info['max_input_channels']}")
            print(f"  Max Output Channels: {info['max_output_channels']}")
            print(f"  Default Sample Rate: {info['default_samplerate']}")
            if info['max_input_channels'] < CHANNELS:
                print(f"WARNING: Device {DEVICE_INDEX} only supports {info['max_input_channels']} input channels, but {CHANNELS} requested.")
        except Exception as e:
            print(f"Failed to query device {DEVICE_INDEX}: {e}")

        print(f"Listening for audio...")
        
        self.is_running = True
        audio_buffer = []
        silent_chunks = 0
        
        # Start the LLM session
        self.llm.start_session()
        
        try:
            # We record at SAMPLE_RATE (e.g. 48000)
            with sd.InputStream(samplerate=SAMPLE_RATE, 
                                device=DEVICE_INDEX, 
                                channels=CHANNELS, 
                                callback=self.audio_callback,
                                blocksize=CHUNK_SIZE):
                while self.is_running:
                    try:
                        chunk = self.audio_queue.get(timeout=1.0)
                        audio_buffer.append(chunk)
                        
                        # Check for silence
                        if np.max(np.abs(chunk)) < SILENCE_THRESHOLD:
                            silent_chunks += 1
                        else:
                            silent_chunks = 0
                        
                        # Process if silence duration reached and we have audio
                        if silent_chunks > (SILENCE_DURATION / CHUNK_DURATION) and len(audio_buffer) > (SAMPLE_RATE / CHUNK_SIZE):
                            print("\n[User silence detected] Processing...")
                            
                            # Flatten buffer
                            full_audio = np.concatenate(audio_buffer).flatten().astype(np.float32)
                            audio_buffer = []
                            silent_chunks = 0
                            
                            # 1. STT + Intensity (STT now handles internal resampling to 16k)
                            text, intensity = self.stt.transcribe(full_audio, samplerate=SAMPLE_RATE)
                            if not text:
                                print("  (No speech detected)")
                                continue
                                
                            print(f"  [User] {text} (Intensity: {intensity:.2f})")
                            
                            # 2. Emotion Detection (Text + Intensity)
                            caller_emotion = self.llm.detect_emotion(text, intensity)
                            print(f"  [Detected Emotion] {caller_emotion}")
                            
                            # 3. LLM Response
                            llm_raw_response = self.llm.get_response(text, caller_emotion)
                            resp_text, resp_emotion = self.parse_llm_response(llm_raw_response)
                            print(f"  [AI] ({resp_emotion}) {resp_text}")
                            
                            # 4. TTS
                            audio_out = self.tts.speak(resp_text, resp_emotion)
                            
                            # 5. Playback
                            if len(audio_out) > 0:
                                sd.play(audio_out, SAMPLE_RATE, device=DEVICE_INDEX)
                                sd.wait()
                                print("  [Finished Speaking] Listening again...")
                                
                    except queue.Empty:
                        continue
        except KeyboardInterrupt:
            print("\nStopping (KeyboardInterrupt)...")
        except Exception as e:
            print(f"Error in main loop: {e}")
        finally:
            self.is_running = False
            # Ensure the session is ended and log is generated
            self.llm.end_session()
            print("--- Call Router AI Stopped ---")

if __name__ == "__main__":
    # Choose 'premade' or 'piper'
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--tts", choices=["premade", "piper"], default="premade")
    args = parser.parse_args()
    
    router = CallRouter(tts_type=args.tts)
    router.run()
