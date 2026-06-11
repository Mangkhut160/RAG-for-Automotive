# -*- coding: utf-8 -*-
import os
import sys
import io

# 设置UTF-8编码
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from flask import Flask, render_template, request, jsonify
from agent_module import Agent
import traceback

app = Flask(__name__)
agent = Agent()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/send_message', methods=['POST'])
def send_message():
    try:
        user_input = request.json.get('user_input')
        image_path = request.json.get('image_path')  # 可选的图像路径参数
        response = agent.handle_query(user_input, image_path)
        return jsonify({'response': response})
    except UnicodeEncodeError as e:
        print(f"UnicodeEncodeError: {e}")
        traceback.print_exc()
        return jsonify({'response': 'Sorry, an encoding error occurred.'}), 500
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
        return jsonify({'response': f'Error processing request: {str(e)}'}), 500


@app.route('/get_dialog_history', methods=['GET'])
def get_dialog_history():
    history = agent.get_dialog_history()
    return jsonify(history)


if __name__ == '__main__':
    app.run(debug=False)
