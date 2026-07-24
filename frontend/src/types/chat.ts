export type SourceType = 'pdf' | 'docx' | 'txt' | 'markdown' | 'website' | 'youtube' | 'unknown';

export interface SourceMetadata {
  chunk_id?: string;
  document_id?: string;
  source_type?: SourceType;
  source_uri?: string;
  title?: string;
  page_number?: number;
  start_seconds?: number;
  end_seconds?: number;
  retrieval_score?: number;
  [key: string]: any;
}

export interface SelectedChunk {
  page_content: string;
  metadata: SourceMetadata;
  score?: number;
}

export interface RetrievalResult {
  original_question: string;
  rewritten_question?: string;
  generated_queries?: string[];
  selected_chunks: SelectedChunk[];
  relevance_scores?: number[];
  source_metadata?: SourceMetadata[];
  hybrid_search_used?: boolean;
}

export interface SourceCitation {
  id: number | string;
  title: string;
  uri?: string;
  type?: string;
  snippet?: string;
  timestamp?: string;
}

export interface ChatResponse {
  conversation_id: string;
  question: string;
  answer: string;
  summary?: string;
  key_points?: string[];
  sources?: SourceCitation[];
  confidence?: number;
  follow_up_questions?: string[];
  retrieval_result?: RetrievalResult;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: string;
  metadata?: {
    retrieval_result?: RetrievalResult;
    sources?: SourceCitation[];
    confidence?: number;
    key_points?: string[];
    follow_up_questions?: string[];
    summary?: string;
    isStreaming?: boolean;
    error?: string;
    [key: string]: any;
  };
}

export interface ConversationSession {
  conversation_id: string;
  created_at: string;
  updated_at: string;
  title?: string;
  message_count?: number;
  metadata?: any;
}

export interface IngestionResult {
  document_id: string;
  source_type: SourceType | string;
  chunks_created: number;
  status: string;
  error_message?: string;
}

export interface IngestPayload {
  input_uri: string;
  document_id?: string;
  re_ingest?: boolean;
  conversation_id?: string;
}
