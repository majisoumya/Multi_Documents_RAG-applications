import {
  ChatResponse,
  ChatMessage,
  ConversationSession,
  IngestionResult,
  IngestPayload,
} from '@/types/chat';

export class ApiError extends Error {
  constructor(public status: number, message: string, public data?: any) {
    super(message);
    this.name = 'ApiError';
  }
}

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || '/api';

export class RAGApiClient {
  private baseUrl: string;

  constructor(baseUrl: string = API_BASE_URL) {
    this.baseUrl = baseUrl.replace(/\/$/, '');
  }

  private async request<T>(
    endpoint: string,
    options: RequestInit = {}
  ): Promise<T> {
    const url = `${this.baseUrl}${endpoint.startsWith('/') ? endpoint : '/' + endpoint}`;
    
    const headers: Record<string, any> = {
      'Content-Type': 'application/json',
      ...options.headers,
    };

    if (options.body instanceof FormData) {
      delete headers['Content-Type'];
    }

    try {
      const response = await fetch(url, { ...options, headers });
      
      let data;
      const contentType = response.headers.get('content-type');
      if (contentType && contentType.includes('application/json')) {
        data = await response.json();
      } else {
        data = await response.text();
      }

      if (!response.ok) {
        const message =
          (typeof data === 'object' && (data.detail || data.error || data.message)) ||
          `Request failed with status ${response.status}`;
        throw new ApiError(response.status, message, data);
      }

      return data as T;
    } catch (error: any) {
      if (error instanceof ApiError) {
        throw error;
      }
      throw new ApiError(500, error.message || 'Network request failed', error);
    }
  }

  /**
   * Send a chat question and receive the full structured ChatResponse.
   */
  async chat(
    question: string,
    conversationId?: string,
    topK: number = 5,
    windowSize: number = 4
  ): Promise<ChatResponse> {
    return this.request<ChatResponse>('/chat', {
      method: 'POST',
      body: JSON.stringify({
        question,
        conversation_id: conversationId,
        top_k: topK,
        window_size: windowSize,
      }),
    });
  }

  /**
   * Send a chat question with real-time streaming (SSE or chunked response).
   * Returns a function that aborts the streaming request.
   */
  chatStream(
    question: string,
    conversationId: string | undefined,
    callbacks: {
      onChunk: (chunkText: string, metadata?: any) => void;
      onComplete: (response: ChatResponse) => void;
      onError: (error: ApiError | Error) => void;
    }
  ): () => void {
    const controller = new AbortController();
    const url = `${this.baseUrl}/chat/stream`;

    (async () => {
      try {
        const response = await fetch(url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Accept: 'text/event-stream',
          },
          body: JSON.stringify({
            question,
            conversation_id: conversationId,
            stream: true,
          }),
          signal: controller.signal,
        });

        if (!response.ok) {
          const errText = await response.text();
          throw new ApiError(response.status, errText || 'Failed to initiate stream');
        }

        const reader = response.body?.getReader();
        const decoder = new TextDecoder('utf-8');
        let accumulatedAnswer = '';
        let finalMetadata: any = null;

        if (!reader) {
          throw new Error('Response body is not readable');
        }

        let buffer = '';
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n\n');
          buffer = lines.pop() || '';

          for (const line of lines) {
            const cleanLine = line.trim();
            if (cleanLine.startsWith('data: ')) {
              const dataStr = cleanLine.substring(6).trim();
              if (dataStr === '[DONE]') {
                break;
              }
              try {
                const parsed = JSON.parse(dataStr);
                if (parsed.chunk || parsed.text || parsed.content) {
                  const textDelta = parsed.chunk || parsed.text || parsed.content;
                  accumulatedAnswer += textDelta;
                  callbacks.onChunk(textDelta, parsed);
                } else if (parsed.answer) {
                  accumulatedAnswer = parsed.answer;
                  finalMetadata = parsed;
                  callbacks.onChunk(parsed.answer, parsed);
                } else if (parsed.retrieval_result || parsed.sources) {
                  finalMetadata = { ...finalMetadata, ...parsed };
                }
              } catch {
                // If pure text chunk
                accumulatedAnswer += dataStr;
                callbacks.onChunk(dataStr);
              }
            }
          }
        }

        // Construct final fallback ChatResponse if complete payload wasn't sent
        const fullResponse: ChatResponse = finalMetadata?.answer
          ? finalMetadata
          : {
              conversation_id: conversationId || 'session-' + Date.now(),
              question,
              answer: accumulatedAnswer || 'Response generated.',
              confidence: finalMetadata?.confidence || 0.95,
              sources: finalMetadata?.sources || [],
              retrieval_result: finalMetadata?.retrieval_result,
              key_points: finalMetadata?.key_points,
              summary: finalMetadata?.summary,
              follow_up_questions: finalMetadata?.follow_up_questions,
            };

        callbacks.onComplete(fullResponse);
      } catch (err: any) {
        if (err.name !== 'AbortError') {
          callbacks.onError(err);
        }
      }
    })();

    return () => controller.abort();
  }

  /**
   * Ingest a document or web URL into the Qdrant vector store.
   */
  async ingest(
    inputUri: string,
    reIngest: boolean = false,
    documentId?: string,
    conversationId?: string
  ): Promise<IngestionResult> {
    const payload: IngestPayload = {
      input_uri: inputUri,
      re_ingest: reIngest,
    };
    if (documentId) {
      payload.document_id = documentId;
    }
    if (conversationId) {
      payload.conversation_id = conversationId;
    }

    return this.request<IngestionResult>('/ingest', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  /**
   * Upload and ingest a file from the user's local device.
   */
  async ingestFile(
    file: File,
    reIngest: boolean = false,
    documentId?: string,
    conversationId?: string
  ): Promise<IngestionResult> {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('re_ingest', String(reIngest));
    if (documentId) {
      formData.append('document_id', documentId);
    }
    if (conversationId) {
      formData.append('conversation_id', conversationId);
    }

    return this.request<IngestionResult>('/ingest/file', {
      method: 'POST',
      body: formData,
    });
  }

  /**
   * Fetch all active conversation sessions.
   */
  async getConversations(): Promise<ConversationSession[]> {
    return this.request<ConversationSession[]>('/conversations', {
      method: 'GET',
    });
  }

  /**
   * Create or register a new conversation session.
   */
  async createConversation(
    conversationId?: string,
    title?: string
  ): Promise<ConversationSession> {
    return this.request<ConversationSession>('/conversations', {
      method: 'POST',
      body: JSON.stringify({
        conversation_id: conversationId,
        title: title || 'New Conversation',
      }),
    });
  }

  /**
   * Fetch the message history for a specific conversation session.
   */
  async getHistory(conversationId: string): Promise<ChatMessage[]> {
    return this.request<ChatMessage[]>(`/conversations/${encodeURIComponent(conversationId)}/history`, {
      method: 'GET',
    });
  }

  /**
   * Delete a conversation session.
   */
  async deleteConversation(conversationId: string): Promise<boolean> {
    try {
      await this.request(`/conversations/${encodeURIComponent(conversationId)}`, {
        method: 'DELETE',
      });
      return true;
    } catch {
      return false;
    }
  }
}

export const apiClient = new RAGApiClient();
