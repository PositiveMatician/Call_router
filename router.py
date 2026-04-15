import os
import sys
import time
import queue
import numpy as np
import sounddevice as sd
import re
from scipy.io import wavfile

from stt import STTProcessor
from llm import LLMProcessor
from tts import TTSProvider
from mislead import FillerManager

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
        self.filler = FillerManager(device_index=DEVICE_INDEX, sample_rate=SAMPLE_RATE)
        self.audio_queue = queue.Queue()
        self.is_running = False

    def audio_callback(self, indata, frames, time, status):
        if status:
            print(status, file=sys.stderr)
        self.audio_queue.put(indata.copy())

    def parse_llm_response(self, raw_text):
        """Parses [EMOTION] and <END_CALL> from the response."""
        resp_emotion = "NEUTRAL"
        end_call = False
        
        # Check for emotion tag
        match = re.search(r"\[([A-Z]+)\]", raw_text)
        if match:
            resp_emotion = match.group(1).upper()
            
        # Check for end call tag
        if "<END_CALL>" in raw_text:
            end_call = True
            
        # Clean text
        clean_text = re.sub(r"\[[A-Z]+\]", "", raw_text)
        clean_text = clean_text.replace("<END_CALL>", "").strip()
        
        return clean_text, resp_emotion, end_call

    def handle_end_call(self):
        """Placeholder for custom logic to be executed when the AI ends the call."""
        print("[Router] <END_CALL> detected. Executing end-of-call handler...")
        # Future: Trigger webhook, hang up via AT command, etc.
        pass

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
                            
                            # START FILLER (Mask Latency)
                            self.filler.start()
                            
                            # Flatten buffer
                            full_audio = np.concatenate(audio_buffer).flatten().astype(np.float32)
                            audio_buffer = []
                            silent_chunks = 0
                            
                            # 1. STT + Intensity (STT now handles internal resampling to 16k)
                            text, intensity = self.stt.transcribe(full_audio, samplerate=SAMPLE_RATE)
                            if not text:
                                print("  (No speech detected)")
                                self.filler.stop()
                                continue
                                
                            print(f"  [User] {text} (Intensity: {intensity:.2f})")
                            
                            # 2. Optimized Unified LLM Response (Detection happens inside)
                            llm_raw_response = self.llm.get_response(text, intensity)
                            resp_text, resp_emotion, should_end = self.parse_llm_response(llm_raw_response)
                            print(f"  [AI] ({resp_emotion}) {resp_text}")
                            
                            # 3. TTS
                            audio_out = self.tts.speak(resp_text, resp_emotion)
                            
                            # STOP FILLER (Transition to real response)
                            self.filler.stop()
                            
                            # 4. Playback
                            if len(audio_out) > 0:
                                sd.play(audio_out, SAMPLE_RATE, device=DEVICE_INDEX)
                                sd.wait()
                                print("  [Finished Speaking] Listening again...")
                                
                            # 5. Handle End Call
                            if should_end:
                                self.handle_end_call()
                                # Optional: self.is_running = False or reset session
                                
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
