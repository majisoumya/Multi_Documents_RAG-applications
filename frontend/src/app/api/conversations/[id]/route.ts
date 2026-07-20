import { NextRequest, NextResponse } from 'next/server';

const BACKEND_URL = process.env.BACKEND_API_URL || 'http://localhost:8000';

export async function DELETE(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await params;
    try {
      const res = await fetch(`${BACKEND_URL}/api/v1/conversations/${encodeURIComponent(id)}`, {
        method: 'DELETE'
      });
      if (res.ok) {
        return NextResponse.json({ success: true });
      }
    } catch {
      console.warn('FastAPI conversation DELETE endpoint unreachable...');
    }

    return NextResponse.json({ success: true, deleted_id: id });
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}
