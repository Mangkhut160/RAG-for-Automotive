# -*- coding: utf-8 -*-
"""
标注工具 - Web界面
"""

from flask import Flask, render_template, request, jsonify
import json
import os

app = Flask(__name__)

# 数据文件路径
DATA_FILE = 'annotated_data.json'

def load_data():
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_data(data):
    with open(DATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


@app.route('/')
def index():
    data = load_data()
    total_questions = len(data['data'])

    # 统计已标注数量
    annotated = 0
    for item in data['data']:
        for doc in item['retrieved_docs']:
            if doc['relevance'] > 0:
                annotated += 1

    return render_template('annotate.html',
                           total_questions=total_questions,
                           total_docs=total_questions * 10,
                           annotated=annotated)


@app.route('/api/question/<int:qid>')
def get_question(qid):
    data = load_data()
    if qid < 1 or qid > len(data['data']):
        return jsonify({'error': 'Question not found'}), 404

    item = data['data'][qid - 1]
    return jsonify({
        'question_id': item['question_id'],
        'question': item['question'],
        'retrieved_docs': item['retrieved_docs'],
        'stage1_top3': item['stage1_top3_doc_ids'],
        'stage2_top3': item['stage2_top3_doc_ids'],
        'stage3_top3': item['stage3_top3_doc_ids'],
        'notes': item.get('notes', ''),
        'total': len(data['data'])
    })


@app.route('/api/annotate', methods=['POST'])
def annotate():
    data = load_data()
    req = request.json

    qid = req.get('question_id')
    doc_rank = req.get('doc_rank')
    relevance = req.get('relevance')

    if qid is None or doc_rank is None or relevance is None:
        return jsonify({'error': 'Missing parameters'}), 400

    # 更新标注
    for doc in data['data'][qid - 1]['retrieved_docs']:
        if doc['rank'] == doc_rank:
            doc['relevance'] = relevance
            doc['auto_annotated'] = False
            break

    save_data(data)
    return jsonify({'success': True})


@app.route('/api/save_notes', methods=['POST'])
def save_notes():
    data = load_data()
    req = request.json

    qid = req.get('question_id')
    notes = req.get('notes', '')

    data['data'][qid - 1]['notes'] = notes
    save_data(data)
    return jsonify({'success': True})


@app.route('/api/export')
def export():
    """导出标注结果"""
    data = load_data()

    # 统计
    stats = {1: 0, 2: 0, 3: 0, 4: 0}
    for item in data['data']:
        for doc in item['retrieved_docs']:
            stats[doc['relevance']] += 1

    return jsonify({
        'total_questions': len(data['data']),
        'statistics': stats,
        'data': data['data']
    })


@app.route('/api/stats')
def stats():
    """获取标注统计"""
    data = load_data()

    stats = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    auto_count = 0
    manual_count = 0

    for item in data['data']:
        for doc in item['retrieved_docs']:
            stats[doc['relevance']] += 1
            if doc.get('auto_annotated', True):
                auto_count += 1
            else:
                manual_count += 1

    return jsonify({
        'total_questions': len(data['data']),
        'total_docs': sum(stats.values()),
        'relevance_distribution': stats,
        'auto_annotated': auto_count,
        'manually_annotated': manual_count,
        'progress': round(manual_count / (sum(stats.values()) - stats[0]) * 100, 1) if sum(stats.values()) > stats[0] else 0
    })


if __name__ == '__main__':
    app.run(debug=True, port=5001)
