import json
from pathlib import Path

base = Path(r'C:\Users\isaca\OneDrive\Desktop\RAG_car\RAG汽车\Intelligent-Q-A-System-for-Automotive-Knowledge-master')
data = json.loads((base / 'retrieval_comparison.json').read_text(encoding='utf-8'))
improved = [r for r in data['detailed_results'] if r['improved']]
regressed = [r for r in data['detailed_results'] if r['original_has_relevant'] and not r['enhanced_has_relevant']]
summary = {
    'improved': [
        {
            'question_id': r['question_id'],
            'question': r['question'],
            'original_max_relevance': r['original_max_relevance'],
            'enhanced_max_relevance': r['enhanced_max_relevance']
        }
        for r in improved
    ],
    'regressed': [
        {
            'question_id': r['question_id'],
            'question': r['question'],
            'original_max_relevance': r['original_max_relevance'],
            'enhanced_max_relevance': r['enhanced_max_relevance']
        }
        for r in regressed
    ]
}
(base / 'retrieval_delta_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print('done')
