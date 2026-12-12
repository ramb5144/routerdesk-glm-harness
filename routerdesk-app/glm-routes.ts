import type { Express, Request, Response } from 'express';
import { createUIMessageStream, createUIMessageStreamResponse } from 'ai';
import { Readable } from 'node:stream';
import { randomUUID } from 'node:crypto';
import { AWS_GLM_MODEL_ID, type GlmBackend, type GlmChatInput, type GlmPermissionMode } from './glm-backend';

const CHAT_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const MESSAGE_ID = /^[A-Za-z0-9_-]{1,200}$/;
const MAX_HISTORY_CHARS = 512 * 1024;

/** Commands require the actual local app origin, preventing cross-site starts. */
export function isTrustedGlmRequest(request: Request, mutation = false) {
  if (!['127.0.0.1', '::1', '::ffff:127.0.0.1'].includes(request.socket.remoteAddress ?? '')) return false;
  const host = request.get('host');
  if (!host) return false;
  let expected: URL;
  try { expected = new URL(`http://${host}`); } catch { return false; }
  if (!['127.0.0.1', 'localhost', '[::1]'].includes(expected.hostname) || expected.port !== String(request.socket.localPort) || expected.username || expected.password || expected.pathname !== '/') return false;
  const origin = request.get('origin');
  if (origin && origin !== expected.origin) return false;
  if (request.get('sec-fetch-site') === 'cross-site') return false;
  if (mutation && (!origin || !request.is('application/json'))) return false;
  return true;
}

export function registerGlmRoutes(app: Express, backend: GlmBackend) {
  const permissions = new Map<string, GlmPermissionMode>();
  let activeChatId: string | undefined;
  const guard = (request: Request, response: Response, mutation = false) => {
    if (isTrustedGlmRequest(request, mutation)) return true;
    response.status(403).json({ error: 'This action must come from the Router Desk window on this computer.' });
    return false;
  };
  const report = (response: Response, error: unknown, status = 502) => response.status(status).json({ error: errorMessage(error) });

  app.get('/api/glm/status', async (request, response) => {
    if (!guard(request, response)) return;
    response.setHeader('Cache-Control', 'no-store');
    try { response.json(await backend.status()); } catch (error) { report(response, error); }
  });
  app.post('/api/glm/refresh', async (request, response) => {
    if (!guard(request, response, true)) return;
    response.setHeader('Cache-Control', 'no-store');
    try { response.json(await backend.status({ refresh: true })); } catch (error) { report(response, error); }
  });
  for (const action of ['start', 'stop'] as const) {
    app.post(`/api/glm/${action}`, async (request, response) => {
      if (!guard(request, response, true)) return;
      try { response.json(await backend[action]()); } catch (error) { report(response, error); }
    });
  }
  app.get('/api/glm/permissions', (request, response) => {
    if (!guard(request, response)) return;
    const chatId = request.query.chatId;
    if (typeof chatId !== 'string' || !CHAT_ID.test(chatId)) return report(response, new Error('A valid chat identifier is required.'), 400);
    response.setHeader('Cache-Control', 'no-store');
    response.json({ mode: permissions.get(chatId) ?? 'sandbox', workspace: backend.workspace });
  });
  app.post('/api/glm/permissions', (request, response) => {
    if (!guard(request, response, true)) return;
    const { chatId, mode } = request.body ?? {};
    if (typeof chatId !== 'string' || !CHAT_ID.test(chatId) || (mode !== 'sandbox' && mode !== 'full')) return report(response, new Error('Choose sandbox or full permissions for a valid chat.'), 400);
    if (activeChatId === chatId) return report(response, new Error('Stop the current response before changing its permissions.'), 409);
    if (!permissions.has(chatId) && permissions.size >= 1000) return report(response, new Error('Too many permission sessions. Restart Router Desk to reset them.'), 429);
    permissions.set(chatId, mode);
    response.json({ mode, workspace: backend.workspace });
  });

  return async function handleGlmChat(request: Request, response: Response) {
    if (request.body?.modelId !== AWS_GLM_MODEL_ID) return false;
    if (!guard(request, response, true)) return true;
    let input: GlmChatInput;
    try { input = parseGlmChat(request.body, permissions); }
    catch (error) { report(response, error, 400); return true; }
    if (activeChatId) { report(response, new Error('GLM is already answering a message. Wait for it to finish or stop that response.'), 409); return true; }
    activeChatId = input.chatId;
    const controller = new AbortController();
    const disconnect = () => { if (!response.writableEnded) controller.abort(); };
    response.once('close', disconnect);
    const stream = createUIMessageStream({
      execute: async ({ writer }) => {
        let textId: string | undefined;
        const closeText = () => {
          if (textId) { writer.write({ type: 'text-end', id: textId }); textId = undefined; }
        };
        writer.write({ type: 'start', messageId: randomUUID(), messageMetadata: { modelId: AWS_GLM_MODEL_ID, webSearch: input.webSearch, agentMode: input.tools, permissionMode: input.permissionMode, createdAt: Date.now() } });
        writer.write({ type: 'start-step' });
        try {
          await backend.chat(input, (event) => {
            if (controller.signal.aborted) return;
            switch (event.event) {
              case 'text':
                if (!textId) { textId = randomUUID(); writer.write({ type: 'text-start', id: textId }); }
                writer.write({ type: 'text-delta', id: textId, delta: event.text });
                break;
              case 'activity':
                writer.write({ type: 'data-glm-activity', data: { text: event.text }, transient: true });
                break;
              case 'tool':
                closeText();
                writer.write({ type: 'tool-input-available', toolCallId: event.toolCallId, toolName: `glm_${event.name}`, input: event.arguments, dynamic: true, providerExecuted: true });
                break;
              case 'tool_result':
                writer.write({ type: 'tool-output-available', toolCallId: event.toolCallId, output: event.result, dynamic: true, providerExecuted: true });
                break;
            }
          }, controller.signal);
          closeText();
          writer.write({ type: 'finish-step' });
          writer.write({ type: 'finish', finishReason: 'stop' });
        } catch (error) {
          closeText();
          if (controller.signal.aborted) writer.write({ type: 'abort', reason: 'The response was stopped.' });
          else writer.write({ type: 'error', errorText: errorMessage(error) });
        } finally {
          activeChatId = undefined;
          response.removeListener('close', disconnect);
        }
      },
      onError: errorMessage,
    });
    const webResponse = createUIMessageStreamResponse({ stream });
    webResponse.headers.forEach((value, key) => response.setHeader(key, value));
    response.status(webResponse.status);
    if (webResponse.body) {
      const readable = Readable.fromWeb(webResponse.body as never);
      readable.on('error', () => controller.abort());
      readable.pipe(response);
    } else response.end();
    return true;
  };
}

export function parseGlmChat(body: unknown, permissions: ReadonlyMap<string, GlmPermissionMode>): GlmChatInput {
  if (!isRecord(body) || typeof body.chatId !== 'string' || !CHAT_ID.test(body.chatId)) throw new Error('A valid chat identifier is required. Start a new conversation in Router Desk.');
  if (!Array.isArray(body.messages) || body.messages.length === 0 || body.messages.length > 200) throw new Error('Send between 1 and 200 chat messages.');
  let total = 0;
  const messages = body.messages.map((message: unknown) => {
    if (!isRecord(message) || (message.role !== 'user' && message.role !== 'assistant') || !Array.isArray(message.parts) || message.parts.length > 100) throw new Error('GLM accepts ordinary user and assistant messages only.');
    let content = '';
    for (const part of message.parts) {
      if (!isRecord(part)) throw new Error('The message contains an invalid part.');
      if (part.type === 'file') throw new Error('This AWS model accepts text only. Paste text from the file; images and PDF attachments are not supported.');
      if (part.type === 'text') {
        if (typeof part.text !== 'string') throw new Error('Message text must be a string.');
        content += part.text;
      }
    }
    total += content.length;
    if (total > MAX_HISTORY_CHARS) throw new Error('This conversation is too large. Start a new chat or send a shorter prompt.');
    return { role: message.role, content, id: message.id } as { role: 'user' | 'assistant'; content: string; id: unknown };
  });
  const current = messages.at(-1)!;
  if (current.role !== 'user' || !current.content.trim()) throw new Error('Send a new text message to GLM. Its tool loop is handled automatically.');
  if (typeof current.id !== 'string' || !MESSAGE_ID.test(current.id)) throw new Error('The user message has an invalid identifier.');
  if (current.content.length > 128 * 1024) throw new Error('This prompt is too large. Send less than 128 KB of text.');
  return {
    chatId: body.chatId,
    messageId: current.id,
    prompt: current.content,
    history: messages.slice(0, -1).filter((message) => message.content).map(({ role, content }) => ({ role, content })),
    permissionMode: permissions.get(body.chatId) ?? 'sandbox',
    tools: body.agentMode !== false,
    webSearch: body.webSearch !== false,
  };
}

function errorMessage(error: unknown) { return error instanceof Error ? error.message.slice(0, 4000) : 'The local GLM operation failed.'; }
function isRecord(value: unknown): value is Record<string, unknown> { return Boolean(value) && typeof value === 'object' && !Array.isArray(value); }
