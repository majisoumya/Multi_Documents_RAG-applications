import { NextRequest, NextResponse } from 'next/server';

const BACKEND_URL = process.env.BACKEND_API_URL || 'http://localhost:8000';

export async function GET(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    try {
      const res = await fetch(`${BACKEND_URL}/api/v1/conversations/${encodeURIComponent(id)}/history`);
      if (res.ok) {
        const data = await res.json();
        return NextResponse.json(data);
      }
    } catch {
      console.warn('FastAPI conversation history endpoint unreachable...');
    }

    // Return realistic initial chat history for mock session
    if (id === 'session-101') {
      return NextResponse.json([
        {
          id: 'msg-1',
          role: 'user',
          content: 'What is a Large Language Model (LLM) according to GeeksForGeeks?',
          timestamp: new Date(Date.now() - 3600000).toISOString()
        },
        {
          id: 'msg-2',
          role: 'assistant',
          content: 'According to the GeeksForGeeks article, **Large Language Models (LLMs)** are deep learning algorithms capable of recognizing, summarizing, translating, predicting, and generating text based on massive datasets trained on transformer self-attention networks.',
          timestamp: new Date(Date.now() - 3590000).toISOString(),
          metadata: {
            confidence: 0.96,
            summary: "LLMs are deep learning transformer models trained on massive datasets to process and generate natural language.",
            key_points: [
              "Trained on massive textual datasets using deep neural networks.",
              "Utilizes self-attention transformer architectures.",
              "Excels at natural language reasoning, summarization, and generation."
            ],
            sources: [
              { id: "Doc #1", title: "Large Language Models (LLM) - GeeksforGeeks", type: "website", uri: "https://www.geeksforgeeks.org/artificial-intelligence/large-language-model-llm/" }
            ],
            retrieval_result: {
              original_question: "What is a Large Language Model (LLM) according to GeeksForGeeks?",
              selected_chunks: [
                {
                  page_content: "Large Language Models (LLMs) are deep learning algorithms that can recognize, summarize, translate, predict and generate text and other content based on knowledge gained from massive datasets.",
                  metadata: {
                    chunk_id: "chunk-1",
                    document_id: "254369e4b151313f",
                    source_type: "website",
                    source_uri: "https://www.geeksforgeeks.org/artificial-intelligence/large-language-model-llm/",
                    retrieval_score: 0.962
                  }
                }
              ]
            }
          }
        }
      ]);
    }

    return NextResponse.json([]);
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}
