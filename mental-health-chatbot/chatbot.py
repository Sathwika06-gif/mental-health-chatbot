# Chatbot logic - uses a small transformer model or OpenAI
# This is minimal: uses transformers pipeline DialoGPT if installed.
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import os
import random

class Chatbot:
    def __init__(self):
        # Try to use small DialoGPT (or GPT-2) local model for offline use.
        model_name = os.getenv("MH_CHAT_MODEL", "microsoft/DialoGPT-small")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(model_name)
            self.generator = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)
        except Exception as e:
            print("Transformer model load failed:", e)
            self.generator = None

    def _fallback_reply(self, user_text, mood):
        # Basic template fallback
        starters = [
            "I'm sorry to hear that.",
            "That sounds difficult.",
            "Thanks for sharing — I hear you."
        ]
        return random.choice(starters) + " " + "Would you like some suggestions to feel better?"

    def get_response(self, user_text, mood="Okay", sentiment=(0,0)):
        polarity, subj = sentiment
        # If transformer available, prompt-engineer a gentle reply
        if self.generator:
            prompt = f"You are an empathetic mental health assistant. The user says: \"{user_text}\". Respond empathetically and offer 2 short suggestions. Keep under 80 words."
            try:
                out = self.generator(prompt, max_length=150, do_sample=True, top_p=0.95, num_return_sequences=1)
                reply = out[0]["generated_text"]
                # crude cleanup
                return reply.split("User:")[0].strip()
            except Exception as e:
                print("Generation error:", e)
                return self._fallback_reply(user_text, mood)
        else:
            return self._fallback_reply(user_text, mood)
