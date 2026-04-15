

import random
import sys
import os
import time
import datetime
import csv
import queue
import threading
import numpy as np
import sounddevice as sd
from scipy.io import wavfile

# Add parent directory to sys.path so we can import core modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from stt import STTProcessor
from inject_audio import inject_audio

"""
Multi-threaded data collection script for capturing and transcribing call audio.
Uses a producer-consumer model:
- Main Thread: Records continuous audio using sd.InputStream (No gaps).
- Worker Thread: Saves WAV, transcribes, updates CSV, and plays "hmmmm" filler.
"""

# Constants from router
DEVICE_INDEX = 8
SAMPLE_RATE = 48000
CHANNELS = 1
CHUNK_DURATION = 5.0  # Seconds
DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "logs", "dataset")
META_PATH = os.path.join(DATASET_DIR, "meta.csv")

# Filler configuration
INJECT_FILLER = True  # If true, plays "hmmmm" between recordings

# Global Queue for inter-thread communication
audio_queue = queue.Queue()
stop_event = threading.Event()

def worker_process_audio():
    """Background worker that processes finished audio chunks."""
    print("[Worker] Processor thread started.")
    stt = STTProcessor()
    
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)

    # Open CSV for appending
    with open(META_PATH, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        if os.path.getsize(META_PATH) == 0:
            writer.writerow(["filename", "transcription"])

        chunk_index = 0
        while not stop_event.is_set() or not audio_queue.empty():
            try:
                # Wait for a chunk with timeout to check stop_event
                audio_chunk = audio_queue.get(timeout=1.0)
                
                # 1. Save WAV
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"chunk_{timestamp}_{chunk_index}.wav"
                filepath = os.path.join(DATASET_DIR, filename)
                
                # Convert to int16 for saving
                audio_int16 = (audio_chunk * 32767).astype(np.int16)
                wavfile.write(filepath, SAMPLE_RATE, audio_int16)
                print(f"\n[Worker] Saved: {filename}")

                # 2. Filler (Acknowledge chunk completion)
                if INJECT_FILLER:
                    print("  [Filler] Injecting 'hmmmm'...")
                    inject_audio(random.choice(["hmmmm" , "uh huh", "okay"]), emotion="NEUTRAL")

                # 3. Transcribe
                print(f"  [Worker] Transcribing...")
                text, _ = stt.transcribe(audio_chunk, samplerate=SAMPLE_RATE)
                print(f"  [STT Result] {text}")
                
                # 4. Log to CSV
                writer.writerow([filename, text])
                csvfile.flush()
                
                chunk_index += 1
                audio_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[Worker Error] {e}")

def audio_callback(indata, frames, time_info, status):
    """Callback for sd.InputStream to collect audio data."""
    if status:
        print(f"[Audio Status] {status}", file=sys.stderr)
    # Collect data in the global buffer
    audio_callback.buffer.append(indata.copy())
    
    # Check if we have enough data for a chunk
    if len(audio_callback.buffer) * (frames / SAMPLE_RATE) >= CHUNK_DURATION:
        full_chunk = np.concatenate(audio_callback.buffer).flatten()
        audio_queue.put(full_chunk)
        audio_callback.buffer = [] # Reset buffer
        print(f"\n[Capture] Chunk completed. Queue size: {audio_queue.qsize()}")

# Initialize static buffer variable
audio_callback.buffer = []

def main():
    print(f"--- Multi-threaded Audio Capture Started ---")
    print(f"Device: {DEVICE_INDEX} | Sample Rate: {SAMPLE_RATE} | Chunk: {CHUNK_DURATION}s")
    
    # Start worker thread
    worker_thread = threading.Thread(target=worker_process_audio, daemon=False)
    worker_thread.start()
    
    try:
        # Start looking for audio
        with sd.InputStream(samplerate=SAMPLE_RATE,
                            device=DEVICE_INDEX,
                            channels=CHANNELS,
                            callback=audio_callback):
            print("Recording... Press Ctrl+C to stop.")
            while not stop_event.is_set():
                time.sleep(1.0)
                
    except KeyboardInterrupt:
        print("\nStopping capture...")
        stop_event.set()
    except Exception as e:
        print(f"Error in main thread: {e}")
        stop_event.set()
    finally:
        print("Waiting for final processing to complete...")
        worker_thread.join()
        print("--- Capture Stopped ---")

if __name__ == "__main__":
    main()

