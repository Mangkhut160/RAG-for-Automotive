import json
from pathlib import Path
import faiss

base = Path(r'C:\Users\isaca\OneDrive\Desktop\RAG_car\RAG汽车\Intelligent-Q-A-System-for-Automotive-Knowledge-master')
text_mapping = json.loads((base / 'data' / 'text_mapping.json').read_text(encoding='utf-8'))
index = faiss.read_index(r'C:\Users\isaca\AppData\Local\Temp\rag_faiss_cache\index.faiss')
report = {
    'index_ntotal': index.ntotal,
    'text_mapping_count': len(text_mapping),
    'max_text_mapping_id': max(int(k) for k in text_mapping.keys()),
    'sample_ids_present': {str(i): (str(i) in text_mapping) for i in [0, 27, 45, 124, 286, 378, 399, 415, 425]}
}
(base / 'index_alignment_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print('done')
