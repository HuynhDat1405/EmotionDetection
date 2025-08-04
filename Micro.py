import speech_recognition as sr
import threading
import time
import pyaudio
import numpy as np
import audioop

class Micro:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.recording_audio = False
        self.text = None
        self.callback = None
        self.p = None
        self.stream = None
        self.CHUNK = 1024  # Kích thước mẫu âm thanh
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 44100
        self.amplitude = 0  # Mức âm thanh hiện tại

    def start_recording(self, callback):
        """Bắt đầu thu âm liên tục và gọi callback với kết quả"""
        self.recording_audio = True
        self.callback = callback
        self.p = pyaudio.PyAudio()
        self.stream = self.p.open(format=self.FORMAT,
                                  channels=self.CHANNELS,
                                  rate=self.RATE,
                                  input=True,
                                  frames_per_buffer=self.CHUNK)
        self.audio_thread = threading.Thread(target=self._process_audio)
        self.audio_thread.daemon = True
        self.audio_thread.start()
        self.amplitude_thread = threading.Thread(target=self._monitor_amplitude)
        self.amplitude_thread.daemon = True
        self.amplitude_thread.start()

    def stop_recording(self):
        """Dừng thu âm"""
        self.recording_audio = False
        self.text = None
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if self.p:
            self.p.terminate()
        self.amplitude = 0

    def _monitor_amplitude(self):
        """Theo dõi mức âm thanh trong thời gian thực"""
        while self.recording_audio:
            try:
                data = self.stream.read(self.CHUNK, exception_on_overflow=False)
                # Tính RMS (mức âm thanh)
                self.amplitude = audioop.rms(data, 2)  # 2 là độ rộng mẫu (paInt16)
                time.sleep(0)  # Cập nhật mỗi 50ms
            except Exception as e:
                print(f"Lỗi khi theo dõi mức âm thanh: {e}")
    def get_amplitude(self):
        """Trả về mức âm thanh hiện tại"""
        return self.amplitude
    def _process_audio(self):
        """Xử lý âm thanh từ micro liên tục và gọi callback với kết quả"""
        with sr.Microphone() as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
            print("Bắt đầu lắng nghe liên tục...")

            while self.recording_audio:
                try:
                    audio = self.recognizer.listen(source, timeout=1, phrase_time_limit=5)
                    try:
                        text = self.recognizer.recognize_google(audio, language="vi-VN")
                        print("Bạn đã nói: " + text)
                        if self.callback:
                            self.callback(text, None)
                    except sr.UnknownValueError:
                        if self.callback:
                            self.callback(None, "")
                    except sr.RequestError as e:
                        if self.callback:
                            self.callback(None, f"Lỗi khi gửi yêu cầu: {e}")
                except sr.WaitTimeoutError:
                    continue
                time.sleep(0)  # Giảm tải CPU