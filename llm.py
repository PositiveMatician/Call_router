import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# Get API Key from environment
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    # Fallback to the known key if not in env (though I just created it)
    GROQ_API_KEY = "GROQ_API_KEY_REDACTED"

DEFAULT_MODEL = "llama-3.1-8b-instant"

class LLMProcessor:
    def __init__(self, model_name=DEFAULT_MODEL):
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model_name = model_name
        self.history = [
            {"role": "system", "content": "You are a helpful and fast AI assistant handling a phone call. Keep responses concise and natural. Use tags like [HAPPY], [ANGRY], [NEUTRAL], [SAD], [FRUSTRATED] at the start of your response to indicate your emotion."}
        ]

    def get_response(self, user_text, emotion=None):
        """Gets a response from Groq based on user text and detected emotion."""
        content = user_text
        if emotion:
            content = f"(Caller sounds {emotion}) {user_text}"
            
        self.history.append({"role": "user", "content": content})
        
        try:
            chat_completion = self.client.chat.completions.create(
                messages=self.history,
                model=self.model_name,
                temperature=0.7,
                max_tokens=150
            )
            response_text = chat_completion.choices[0].message.content
            self.history.append({"role": "assistant", "content": response_text})
            return response_text
        except Exception as e:
            print(f"Error in Groq API: {e}")
            return "[NEUTRAL] I'm sorry, I'm having trouble processing that right now."

    def detect_emotion(self, text, intensity=0.0):
        """Helper to detect emotion from text and audio intensity."""
        prompt = f"Analyze the emotion of this transcribed phone text: '{text}'. Intensity score (0-1): {intensity}. Return ONLY the word: HAPPY, ANGRY, NEUTRAL, SAD, or FRUSTRATED. No other text."
        
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model_name,
                temperature=0.0,
                max_tokens=5
            )
            resp = chat_completion.choices[0].message.content.strip().upper()
            # Basic validation
            for valid in ["HAPPY", "ANGRY", "NEUTRAL", "SAD", "FRUSTRATED"]:
                if valid in resp:
                    return valid
            return "NEUTRAL"
        except:
            return "NEUTRAL"

    def clear_history(self):
        self.history = [self.history[0]]

if __name__ == "__main__":
    # Quick test
    llm = LLMProcessor()
    resp = llm.get_response("Hello, I am having a great day!")
    print(f"Response: {resp}")
    emotion = llm.detect_emotion("I AM SO MAD RIGHT NOW!!", intensity=0.9)
    print(f"Detected Emotion: {emotion}")
