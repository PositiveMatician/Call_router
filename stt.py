import numpy as np
import collections
from faster_whisper import WhisperModel
import io
import time

class STTProcessor:
    def __init__(self, model_size="base", device="cpu", compute_type="int8"):
        print(f"Loading STT Model ({model_size})...")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        print("STT Model Loaded.")

    def transcribe(self, audio_data, samplerate=48000):
        """
        Transcribes audio data (numpy array) to text.
        audio_data: np.array (float32)
        """
        if len(audio_data) == 0:
            return "", 0.0
            
        # Resample to 16kHz if necessary (Whisper expects 16k)
        if samplerate != 16000:
            from scipy.signal import resample
            num_samples = int(len(audio_data) * 16000 / samplerate)
            audio_data = resample(audio_data, num_samples)
            
        # Calculate loudness (RMS) after resampling or before?
        # Let's do it on the original data or resampled. Resampled is fine.
        rms = np.sqrt(np.mean(audio_data**2))
        intensity = min(rms * 10, 1.0) # Normalize loosely to 0-1
        
        # Transcribe
        segments, info = self.model.transcribe(audio_data, beam_size=5)
        text = " ".join([segment.text for segment in segments]).strip()
        
        return text, intensity

    def get_segments(self, audio_data):
        """Advanced stream-like segmenting if needed."""
        segments, _ = self.model.transcribe(audio_data)
        return list(segments)

if __name__ == "__main__":
    # Test with dummy data
    stt = STTProcessor()
    dummy_audio = np.random.uniform(-0.1, 0.1, 16000).astype(np.float32)
    text, intensity = stt.transcribe(dummy_audio)
    print(f"Text: '{text}', Intensity: {intensity}")
