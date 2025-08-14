# ml_service/ml_model.py

from flask import Flask, request, jsonify
from utils.extracttext import extract_text_from_file
from utils.inference import process_queries_parallel
import time 

app = Flask(__name__)

EXPECTED_TOKEN = "09934463ac7829407b11b01b66603d5a32ae1eb35d8505037587c6d1ea4adc62"

@app.route('/ml/predict', methods=['POST'])
def predict():
    start_time = time.perf_counter()
    auth_header = request.headers.get('Authorization', '')
    print("🔐 Received Authorization Header:", repr(auth_header))  # Debug log

    if not auth_header.startswith('Bearer '):
        return jsonify({"error": "Missing or invalid Authorization header"}), 401

    token = auth_header[len("Bearer "):].strip()
    if token != EXPECTED_TOKEN:
        return jsonify({"error": "Unauthorized"}), 403

    data = request.get_json()
    print("📥 Payload received:", data)

    file_path = data.get('documents') or data.get('document_path')
    questions = data.get('questions') or [data.get('question')]

    if not file_path or not questions:
        return jsonify({"error": "Missing file_path or questions"}), 400

    try:
        extracted_text = extract_text_from_file(file_path)
        from concurrent.futures import ThreadPoolExecutor

        results = process_queries_parallel(questions, extracted_text, max_workers=1)
        flat_answers = []
        for decision in results:
            if isinstance(decision, dict) and "answers" in decision:
                flat_answers.extend(decision["answers"])
            else:
                flat_answers.append(decision)


        end_time = time.perf_counter()  # ⏱️ End timer here
        total_time = round(end_time - start_time, 3)
        print(f"🕒 Total prediction time: {total_time} seconds")

        return jsonify(flat_answers)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(port=5001)
