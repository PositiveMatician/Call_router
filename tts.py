import os
import subprocess
import numpy as np
import asyncio
import edge_tts
import tempfile
from abc import ABC, abstractmethod

# Constants
SAMPLE_RATE = 16000

class BaseTTS(ABC):
    @abstractmethod
    def synthesize(self, text, emotion=None):
        """Returns numpy array of audio data (float32)."""
        pass

class PiperTTS(BaseTTS):
    def __init__(self, piper_exe="assets/piper/piper", model="assets/en_US-amy-medium.onnx"):
        self.piper_exe = piper_exe
        self.model = model

    def synthesize(self, text, emotion=None):
        """Uses the Piper binary to generate PCM and converts to NP array."""
        if not os.path.exists(self.piper_exe):
            print(f"Error: Piper executable not found at {self.piper_exe}")
            return np.array([], dtype=np.float32)

        # Basic emotion support for Piper: can't do much without multiple models
        # but we can log it for later.
        print(f"  [Piper] Synthesizing ({emotion or 'Neutral'}): {text}")
        
        proc = subprocess.Popen(
            [self.piper_exe, "--model", self.model, "--output-raw"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL
        )
        
        audio_data, _ = proc.communicate(input=text.encode())
        audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        return audio_np

class EdgeTTS(BaseTTS):
    """Premade engine using Edge-TTS (requires internet but high quality)."""
    VOICES = {
        "HAPPY": "en-US-AnaNeural",
        "ANGRY": "en-US-ChristopherNeural",
        "SAD": "en-US-JennyNeural",
        "FRUSTRATED": "en-US-GuyNeural",
        "NEUTRAL": "en-US-AvaNeural"
    }

    def synthesize(self, text, emotion=None):
        emotion = (emotion or "NEUTRAL").upper()
        voice = self.VOICES.get(emotion, self.VOICES["NEUTRAL"])
        
        print(f"  [EdgeTTS] Synthesizing ({emotion}) with {voice}: {text}")
        
        async def _generate():
            communicate = edge_tts.Communicate(text, voice)
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                await communicate.save(tmp.name)
                tmp_path = tmp.name
            
            # Convert mp3 to pcm using ffmpeg if available, 
            # or just use a simple lib. For now, we'll use subprocess ffmpeg
            # because it's reliable on Linux.
            out_path = tmp_path.replace(".mp3", ".wav")
            subprocess.run(["ffmpeg", "-y", "-i", tmp_path, "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "f32le", out_path], 
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            audio_np = np.fromfile(out_path, dtype=np.float32)
            os.remove(tmp_path)
            os.remove(out_path)
            return audio_np

        return asyncio.run(_generate())

class TTSProvider:
    """Factory to get the preferred TTS engine."""
    def __init__(self, engine_type="premade"):
        if engine_type == "premade":
            self.engine = EdgeTTS()
        else:
            self.engine = PiperTTS()

    def speak(self, text, emotion=None):
        return self.engine.synthesize(text, emotion)

if __name__ == "__main__":
    # Test
    provider = TTSProvider(engine_type="premade")
    audio = provider.speak("Hello! I am happy to help you.", emotion="HAPPY")
    print(f"Generated {len(audio)} samples.")
