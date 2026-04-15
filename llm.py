import os
import json
import datetime
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# Get API Key from environment
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    GROQ_API_KEY = "GROQ_API_KEY_REDACTED"

DEFAULT_MODEL = "llama-3.1-8b-instant"
CONFIG_PATH = "persona.json"
LOG_DIR = "logs"

class LLMProcessor:
    def __init__(self, model_name=DEFAULT_MODEL):
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model_name = model_name
        self.history = []
        self.persona = ""
        self.instructions = ""
        self.session_active = False
        self.load_config()

    def load_config(self):
        """Loads persona and instructions from JSON."""
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, 'r') as f:
                data = json.load(f)
                self.persona = data.get("persona", "You are a helpful assistant.")
                self.instructions = "\n".join(data.get("instructions", []))
        else:
            self.persona = "You are a helpful and fast AI assistant."
            self.instructions = "Keep responses concise."

    def start_session(self):
        """Initializes a new conversation session."""
        self.session_active = True
        system_prompt = f"{self.persona}\n\nCORE RULES:\n{self.instructions}"
        self.history = [{"role": "system", "content": system_prompt}]
        print("[LLM] Session started with persona config (Single-call mode).")

    def get_response(self, user_text, intensity=0.0):
        """Gets a unified response from Groq including emotion and termination check."""
        if not self.session_active:
            self.start_session()

        # Combine intensity into the user message for single-call processing
        content = f"(Audio intensity: {intensity:.2f}) {user_text}"
            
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
            return "[NEUTRAL] I'm sorry, could you repeat that? <END_CALL>"

    def end_session(self):
        """Ends the session, generates a summary, and logs it."""
        if not self.session_active or len(self.history) <= 1:
            return
            
        print("[LLM] Ending session and generating summary...")
        summary = self.generate_summary()
        self.save_log(summary)
        self.session_active = False
        self.history = []

    def generate_summary(self):
        """Asks the LLM to summarize the conversation history."""
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in self.history if m['role'] != 'system'])
        prompt = f"Summarize the following phone call conversation concisely for a log entry. Focus on what the caller wanted and what the resolution was:\n\n{history_text}"
        
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model_name,
                temperature=0.0,
                max_tokens=200
            )
            return chat_completion.choices[0].message.content.strip()
        except:
            return "Call ended. Error generating summary."

    def save_log(self, summary):
        """Saves the summary to a file in the logs directory."""
        if not os.path.exists(LOG_DIR):
            os.makedirs(LOG_DIR)
            
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_file = os.path.join(LOG_DIR, "call_summaries.log")
        
        with open(log_file, "a") as f:
            f.write(f"--- CALL LOG | {timestamp} ---\n")
            f.write(f"{summary}\n\n")
        print(f"[LLM] Summary logged to {log_file}")

    def detect_emotion(self, text, intensity=0.0):
        """DEPRECATED: Emotion detection is now handled in get_response."""
        return "NEUTRAL"

if __name__ == "__main__":
    llm = LLMProcessor()
    llm.start_session()
    print(llm.get_response("Hello, I'm calling about the missing package.", intensity=0.8))
