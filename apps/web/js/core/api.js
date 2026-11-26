// Thin fetch client. Identity headers are injected from the currently selected persona.

export class ApiError extends Error {
  constructor(status, detail) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
  }
}

function describeDetail(payload, fallback) {
  const detail = payload?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg).join('; ');
  return fallback;
}

export class ApiClient {
  /** @param {() => Record<string,string>} identityHeaders */
  constructor(identityHeaders) {
    this.identityHeaders = identityHeaders;
  }

  buildUrl(path, query) {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(query ?? {})) {
      if (value !== undefined && value !== null && value !== '') params.set(key, String(value));
    }
    const qs = params.toString();
    return qs ? `${path}?${qs}` : path;
  }

  buildHeaders(hasBody) {
    return {
      Accept: 'application/json',
      ...(hasBody ? { 'Content-Type': 'application/json' } : {}),
      ...this.identityHeaders(),
    };
  }

  async request(method, path, { body, query } = {}) {
    const response = await fetch(this.buildUrl(path, query), {
      method,
      headers: this.buildHeaders(body !== undefined),
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      throw new ApiError(response.status, describeDetail(payload, `Request failed (${response.status})`));
    }
    return payload;
  }

  get(path, query) {
    return this.request('GET', path, { query });
  }

  post(path, body) {
    return this.request('POST', path, { body: body ?? {} });
  }

  /**
   * POST and consume a Server-Sent Events stream.
   * @param {(event: string, data: any) => void} onEvent
   */
  async stream(path, body, onEvent) {
    const response = await fetch(path, {
      method: 'POST',
      headers: { ...this.buildHeaders(true), Accept: 'text/event-stream' },
      body: JSON.stringify(body),
    });
    if (!response.ok || !response.body) {
      const payload = await response.json().catch(() => null);
      throw new ApiError(response.status, describeDetail(payload, `Stream failed (${response.status})`));
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split('\n\n');
      buffer = frames.pop() ?? '';
      for (const frame of frames) dispatchFrame(frame, onEvent);
    }
    if (buffer.trim()) dispatchFrame(buffer, onEvent);
  }
}

function dispatchFrame(frame, onEvent) {
  let event = 'message';
  const dataLines = [];
  for (const line of frame.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim();
    else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
  }
  if (dataLines.length) onEvent(event, JSON.parse(dataLines.join('\n')));
}
