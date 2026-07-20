import { NextRequest, NextResponse } from 'next/server';

const BACKEND_URL = process.env.BACKEND_API_URL || 'http://localhost:8000';

let mockSessions = [
  {
    conversation_id: 'session-101',
    title: 'What is an LLM according to GeeksForGeeks?',
    created_at: new Date(Date.now() - 3600000).toISOString(),
    updated_at: new Date(Date.now() - 3600000).toISOString(),
    message_count: 4
  },
  {
    conversation_id: 'session-102',
    title: 'Qdrant HNSW and BM25 Hybrid Indexing Specs',
    created_at: new Date(Date.now() - 86400000).toISOString(),
    updated_at: new Date(Date.now() - 86400000).toISOString(),
    message_count: 6
  }
];

export async function GET() {
  try {
    try {
      const res = await fetch(`${BACKEND_URL}/api/v1/conversations`);
      if (res.ok) {
        const data = await res.json();
        return NextResponse.json(data);
      }
    } catch {
      console.warn('FastAPI conversations endpoint unreachable, using fallback sessions...');
    }
    return NextResponse.json(mockSessions);
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    try {
      const res = await fetch(`${BACKEND_URL}/api/v1/conversations`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
      if (res.ok) {
        const data = await res.json();
        return NextResponse.json(data);
      }
    } catch {
      console.warn('FastAPI conversations POST endpoint unreachable...');
    }

    const newSession = {
      conversation_id: body.conversation_id || `session-${Date.now()}`,
      title: body.title || 'New Conversation',
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      message_count: 0
    };
    mockSessions.unshift(newSession);
    return NextResponse.json(newSession);
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}
