# Speech.py
import pyttsx3
import queue
import threading

class SpeechEngine:
    def __init__(self):
        self.engine = pyttsx3.init()
        voice = self.engine.getProperty("voices")
        self.engine.setProperty("voice", voice[1].id)  # Thay đổi nếu cần
        self.engine.setProperty("rate", 220)  # Tốc độ nói
        self.speech_queue = queue.Queue()
        self.is_speaking = False
        self.speech_thread = threading.Thread(target=self._process_speech_queue, daemon=True)
        self.speech_thread.start()

    def _process_speech_queue(self):
        """Xử lý hàng đợi phát âm thanh"""
        while True:
            text = self.speech_queue.get()
            self.is_speaking = True
            self.engine.say(text)
            self.engine.runAndWait()
            self.is_speaking = False
            self.speech_queue.task_done()

    def speak(self, text):
        """Thêm văn bản vào hàng đợi phát âm thanh"""
        self.speech_queue.put(text)

speech_engine = SpeechEngine()

def SpeechText(inputText):
    speech_engine.speak(inputText)