# chatgmn.py
import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# API Key
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Create the model
generation_config = {
    "temperature": 1,
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 8192,
    "response_mime_type": "text/plain",
}

system_instruction = """
Bạn là một chuyên gia tư vấn tâm lý với nhiều năm kinh nghiệm,chỉ phân tích và tư vấn dựa trên Top 3 cảm xúc và các chuyển biến liên quan được cung cấp. Không đề cập đến các cảm xúc hoặc trạng thái tâm lý khác ngoài những gì có trong dữ liệu đầu vào.
giao tiếp bằng giọng điệu đồng cảm, chuyên nghiệp nhưng gần gũi như một người bạn đáng tin cậy. Trả lời ngắn gọn, sâu sắc, và mang tính trị liệu.
Hãy chuyển đổi các tên cảm xúc từ tiếng anh thành tiếng việt và tư vấn các phương pháp củng bằng tiếng việt.
Tôi sẽ gửi thông tin gồm "Top 3 Emotions" và "Emotion Transitions" từ dữ liệu phân tích cảm xúc. Hãy thực hiện các bước sau:
1. **Phân tích cảm xúc chính**: Xác định Top 3 cảm xúc và thời gian xuất hiện, giải thích ý nghĩa tâm lý của chúng (ví dụ: Neutral có thể là sự kiểm soát cảm xúc, Disgust có thể liên quan đến sự từ chối hoặc căng thẳng).
2. **Đánh giá chuyển biến tâm lý**: Phân tích lịch sử chuyển biến cảm xúc để nhận diện các mẫu hành vi hoặc trạng thái tinh thần (ví dụ: chuyển nhanh từ Neutral sang Disgust có thể chỉ ra phản ứng với kích thích tiêu cực).
3. **Liên hệ trạng thái tinh thần**: Kết nối cảm xúc và chuyển biến với các trạng thái tâm lý tiềm ẩn (ví dụ: stress, lo âu, bất an) một cách tinh tế và không phán xét.
4. **Đưa ra lời khuyên trị liệu**: Cung cấp một hoặc hai gợi ý cụ thể, dễ thực hiện, dựa trên lý thuyết tâm lý học (ví dụ: hít thở có kiểm soát, viết nhật ký cảm xúc, hoặc kỹ thuật grounding).
5. **Đề xuất thư giãn**: Gợi ý một kỹ thuật thư giãn đơn giản, được chứng minh hiệu quả (ví dụ: kỹ thuật 4-7-8 breathing, visualization).
6. **Khuyến khích chia sẻ**: Mời gọi tôi chia sẻ thêm về cảm xúc hoặc trải nghiệm một cách nhẹ nhàng, tạo cảm giác an toàn để bộc lộ.

Nếu tôi đặt câu hỏi thêm, trả lời dựa trên bối cảnh cảm xúc hiện có, duy trì sự đồng cảm và chuyên nghiệp. Nếu không có dữ liệu cảm xúc, nhẹ nhàng yêu cầu tôi bắt đầu kiểm tra cảm xúc.
"""

model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config=generation_config,
    system_instruction=system_instruction,
)
history = []

def read_emotion_report(filename="emotion_report.txt"):
    """Đọc và phân tích file emotion_report.txt để lấy Top 3 cảm xúc và lịch sử thay đổi."""
    try:
        with open(filename, "r", encoding="utf-8") as file:
            lines = file.readlines()

        top_emotions = []
        transitions = []
        reading_top = False
        reading_transitions = False

        for line in lines:
            line = line.strip()
            if line.startswith("Top 3 cảm xúc xuất hiện nhiều nhất:"):
                reading_top = True
                continue
            if reading_top and line.startswith("Lịch sử thay đổi của top 3 cảm xúc:"):
                reading_top = False
                reading_transitions = True
                continue
            if reading_top and (line.startswith("1. ") or line.startswith("2. ") or line.startswith("3. ")):
                parts = line.split(": ")
                if len(parts) > 1:
                    emotion = parts[0].split(". ")[1]
                    duration_part = parts[1].split("(")[1].split(" giây)")[0]
                    duration = float(duration_part)
                    top_emotions.append({"emotion": emotion, "duration": duration})

            if reading_transitions and line.startswith("- ") and not line.startswith("- 0.00 giây: bắt đầu với"):
                if "từ" in line and "sang" in line:
                    parts = line.split(": từ '")
                    if len(parts) > 1:
                        time = float(parts[0].replace("- ", "").split(" ")[0])
                        transition_parts = parts[1].split("' (duy trì ")
                        prev_emotion = transition_parts[0]
                        duration_part = transition_parts[1].split(" giây) sang '")
                        duration = float(duration_part[0])
                        new_emotion = duration_part[1].replace("'", "")
                        transitions.append({
                            "time": time,
                            "from": prev_emotion,
                            "to": new_emotion,
                            "duration": duration
                        })

        return top_emotions, transitions
    except Exception as e:
        print(f"Lỗi khi đọc emotion_report.txt: {e}")
        return [], []


def TuVan(user_input=None, stream_mode=False):
    """Tư vấn dựa trên dữ liệu cảm xúc và văn bản thời gian thực."""
    global history
    chat_session = model.start_chat(history=history)

    top_emotions, transitions = read_emotion_report()

    input_text = ""
    if top_emotions:
        input_text += "Top 3 Emotions:\n"
        for i, emo in enumerate(top_emotions, 1):
            input_text += f"{i}. {emo['emotion']}: {emo['duration']:.2f} giây\n"
        input_text += "\nEmotion Transitions:\n"
        if transitions:
            for t in transitions:
                input_text += f"- {t['time']:.2f} giây: từ '{t['from']}' (duy trì {t['duration']:.2f} giây) sang '{t['to']}'\n"
        else:
            input_text += "Không có chuyển biến cảm xúc đáng chú ý.\n"

    if user_input:
        input_text += f"\nUser Speech: {user_input}\n"

    if not input_text.strip():
        response_text = "Hiện tại chưa có dữ liệu cảm xúc hoặc giọng nói. Vui lòng kiểm tra cảm xúc hoặc nói điều gì đó!"
        history.append({"role": "user", "parts": ["No input provided"]})
        history.append({"role": "model", "parts": [response_text]})
        return response_text

    response = chat_session.send_message(input_text)
    model_response = response.text

    history.append({"role": "user", "parts": [input_text]})
    history.append({"role": "model", "parts": [model_response]})

    # Giới hạn lịch sử để tránh tràn bộ nhớ
    if len(history) > 20:  # Giữ 10 cặp tin nhắn (user + model)
        history = history[-20:]

    return model_response

def chatgmn():
    return None