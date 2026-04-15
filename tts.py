import os
import subprocess
import numpy as np
import asyncio
import edge_tts
import tempfile
import re
from abc import ABC, abstractmethod

# Constants
DEFAULT_SAMPLE_RATE = 48000

class BaseTTS(ABC):
    def __init__(self, sample_rate=DEFAULT_SAMPLE_RATE):
        self.sample_rate = sample_rate

    @abstractmethod
    def synthesize(self, text, emotion=None):
        """Returns numpy array of audio data (float32)."""
        pass

class PiperTTS(BaseTTS):
    def __init__(self, sample_rate=DEFAULT_SAMPLE_RATE, piper_exe="assets/piper/piper", model="assets/en_US-amy-medium.onnx"):
        super().__init__(sample_rate)
        self.piper_exe = piper_exe
        self.piper_exe = piper_exe
        self.model = model

    def synthesize(self, text, emotion=None):
        if not os.path.exists(self.piper_exe):
            return np.array([], dtype=np.float32)
        
        proc = subprocess.Popen(
            [self.piper_exe, "--model", self.model, "--output-raw"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL
        )
        audio_data, _ = proc.communicate(input=text.encode())
        audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        
        # Resample if requested rate is different from Piper's default (usually 22050 or 16000)
        # Assuming amy-medium is 22050 or 16000. Let's assume 22050 for high quality models, 
        # but the project earlier used 16000. Let's use 16000 as base for Piper.
        PIPER_BASE_RATE = 16000 
        if self.sample_rate != PIPER_BASE_RATE:
            from scipy.signal import resample
            num_samples = int(len(audio_np) * self.sample_rate / PIPER_BASE_RATE)
            audio_np = resample(audio_np, num_samples)
            
        return audio_np

class EdgeTTS(BaseTTS):
    """Premade engine using Edge-TTS with Multi-lingual support."""
    def __init__(self, sample_rate=DEFAULT_SAMPLE_RATE):
        super().__init__(sample_rate)

    # Maps Language + Emotion to Voice
    VOICE_CONFIG = {
        "en": {
            "HAPPY": "en-US-AnaNeural",
            "ANGRY": "en-US-ChristopherNeural",
            "SAD": "en-US-JennyNeural",
            "FRUSTRATED": "en-US-GuyNeural",
            "NEUTRAL": "en-US-AvaNeural"
        },
        "hi": {
            "HAPPY": "hi-IN-SwaraNeural",
            "ANGRY": "hi-IN-SwaraNeural", # Swara is versatile, but we'll use same for now
            "SAD": "hi-IN-SwaraNeural",
            "FRUSTRATED": "hi-IN-SwaraNeural",
            "NEUTRAL": "hi-IN-SwaraNeural"
        }
    }

    def detect_language(self, text):
        """Simple check for Hindi (Devanagari) characters."""
        if re.search("[\u0900-\u097F]+", text):
            return "hi"
        return "en"

    def synthesize(self, text, emotion=None):
        lang = self.detect_language(text)
        emotion = (emotion or "NEUTRAL").upper()
        
        # Get voice from config
        voices = self.VOICE_CONFIG.get(lang, self.VOICE_CONFIG["en"])
        voice = voices.get(emotion, voices["NEUTRAL"])
        
        print(f"  [EdgeTTS] Synthesizing ({lang}/{emotion}) with {voice}: {text}")
        
        async def _generate():
            communicate = edge_tts.Communicate(text, voice)
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                await communicate.save(tmp.name)
                tmp_path = tmp.name
            
            out_path = tmp_path.replace(".mp3", ".wav")
            subprocess.run(["ffmpeg", "-y", "-i", tmp_path, "-ar", str(self.sample_rate), "-ac", "1", "-f", "f32le", out_path], 
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            audio_np = np.fromfile(out_path, dtype=np.float32)
            os.remove(tmp_path)
            os.remove(out_path)
            return audio_np

        return asyncio.run(_generate())

class TTSProvider:
    def __init__(self, engine_type="premade", sample_rate=DEFAULT_SAMPLE_RATE):
        if engine_type == "premade":
            self.engine = EdgeTTS(sample_rate=sample_rate)
        else:
            self.engine = PiperTTS(sample_rate=sample_rate)
        self.sample_rate = sample_rate

    def speak(self, text, emotion=None):
        return self.engine.synthesize(text, emotion)

if __name__ == "__main__":
    provider = TTSProvider(engine_type="premade")
    # Test English
    provider.speak("Hello, happy to see you!", emotion="HAPPY")
    # Test Hindi
    provider.speak("नमस्ते, आप कैसे हैं?", emotion="NEUTRAL")
