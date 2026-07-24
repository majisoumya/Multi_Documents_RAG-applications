import urllib.request
import json

req = urllib.request.Request(
    'http://localhost:8000/api/v1/chat/stream',
    data=json.dumps({'question': 'summarize the video', 'conversation_id': 'test-session', 'stream': True}).encode('utf-8'),
    headers={'Content-Type': 'application/json'}
)

with urllib.request.urlopen(req) as res:
    lines = []
    for line in res:
        line_str = line.decode('utf-8').strip()
        if line_str.startswith('data: '):
            lines.append(line_str)
    
    with open("d:/coding world/projects/RAG_applications/test_sse_lines.txt", "w", encoding="utf-8") as f:
        for l in lines[-5:]:
            f.write(l + "\n")
