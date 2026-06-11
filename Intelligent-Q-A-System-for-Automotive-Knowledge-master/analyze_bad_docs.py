import json
from collections import Counter
from pathlib import Path

base = Path(r'C:\Users\isaca\OneDrive\Desktop\RAG_car\RAG汽车\Intelligent-Q-A-System-for-Automotive-Knowledge-master')
comparison = json.loads((base / 'retrieval_comparison.json').read_text(encoding='utf-8'))
text_mapping = json.loads((base / 'data' / 'text_mapping.json').read_text(encoding='utf-8'))

orig_counter = Counter()
enh_counter = Counter()
orig_examples = {}
enh_examples = {}

for row in comparison['detailed_results']:
    orig = row.get('original_top1_text', '')
    enh = row.get('enhanced_top1_text', '')
    for doc_id, text in text_mapping.items():
        if orig and text[:120] == orig[:120]:
            doc_id_int = int(doc_id)
            orig_counter[doc_id_int] += 1
            orig_examples.setdefault(doc_id_int, []).append(row['question'])
            break
    for doc_id, text in text_mapping.items():
        if enh and text[:120] == enh[:120]:
            doc_id_int = int(doc_id)
            enh_counter[doc_id_int] += 1
            enh_examples.setdefault(doc_id_int, []).append(row['question'])
            break

report = {
    'original_top_docs': [
        {
            'doc_id': doc_id,
            'count': count,
            'questions': orig_examples[doc_id][:10],
            'text_preview': text_mapping[str(doc_id)][:500]
        }
        for doc_id, count in orig_counter.most_common(10)
    ],
    'enhanced_top_docs': [
        {
            'doc_id': doc_id,
            'count': count,
            'questions': enh_examples[doc_id][:10],
            'text_preview': text_mapping[str(doc_id)][:500]
        }
        for doc_id, count in enh_counter.most_common(10)
    ]
}

(base / 'dominant_bad_docs.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print('done')
