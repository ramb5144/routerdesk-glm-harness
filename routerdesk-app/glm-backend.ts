import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { homedir } from 'node:os';
import { join } from 'node:path';

export const AWS_GLM_MODEL_ID = 'aws/glm-5.3-flash-iq1s';
export const GLM_RESOURCE_FRESHNESS_MS = 60_000;
export type GlmPermissionMode = 'sandbox' | 'full';
export type GlmResourceSummary = {
  instances: number;
  volumes: number;
  securityGroups: number;
  keyPairs: number;
  instanceStates: string[];
};
export type GlmSnapshot = {
  phase: 'stopped' | 'checking' | 'starting' | 'booting' | 'loading' | 'ready' | 'stopping' | 'error';
  detail: string;
  instanceId?: string | null;
  zone?: string | null;
  hourlyUsd?: number | null;
  expiresAt?: string | null;
  elapsedSeconds?: number;
  canStart: boolean;
  canStop: boolean;
  workspace: string;
  maxHourly: number;
  maxMinutes: number;
  idleMinutes: number;
  logs: string[];
  endpoint?: string | null;
  resourceUsage: 'active' | 'cleanup' | 'none' | 'unknown';
  resourcesCheckedAt: string | null;
  resourceSummary: GlmResourceSummary | null;
  resourceScope: string;
  lastResourceError: string | null;
  isRefreshing: boolean;
};
export type GlmChatInput = {
  chatId: string;
  messageId: string;
  prompt: string;
  history: { role: 'user' | 'assistant'; content: string }[];
  permissionMode: GlmPermissionMode;
  tools: boolean;
  webSearch: boolean;
};
export type GlmChatEvent =
  | { event: 'text'; text: string }
  | { event: 'activity'; text: string }
  | { event: 'tool'; toolCallId: string; name: string; arguments: unknown }
  | { event: 'tool_result'; toolCallId: string; name: string; result: unknown }
  | { event: 'done'; data?: unknown };

/** Injectable only by the local host process, never by renderer input. */
export interface GlmBackend {
  readonly workspace: string;
  status(options?: { refresh?: boolean }): Promise<GlmSnapshot>;
  start(): Promise<GlmSnapshot>;
  stop(): Promise<GlmSnapshot>;
  chat(input: GlmChatInput, onEvent: (event: GlmChatEvent) => void, signal: AbortSignal): Promise<void>;
  close(): Promise<void>;
}

type RpcMessage = Record<string, unknown> & { id: string; event: string };
type PendingRequest = {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
  onEvent?: (message: RpcMessage) => void;
  timer: NodeJS.Timeout;
};
const MAX_LINE_BYTES = 2 * 1024 * 1024;
const MAX_CHAT_WORKERS = 8;

/** A child owns its pipes and PID; no process lookup or arbitrary PID signaling. */
class JsonLineWorker {
  private readonly child: ChildProcessWithoutNullStreams;
  private readonly pending = new Map<string, PendingRequest>();
  private readonly exited: Promise<void>;
  private closed = false;
  private buffer = '';
  private stopPromise?: Promise<void>;

  constructor(script: string, root: string, private readonly detached = false) {
    const guiPath = [join(homedir(), '.local/bin'), '/opt/homebrew/bin', '/usr/local/bin', '/usr/bin', '/bin', '/usr/sbin', '/sbin'];
    const env: NodeJS.ProcessEnv = { ...process.env, PATH: [...guiPath, process.env.PATH ?? ''].join(':'), PYTHONUNBUFFERED: '1' };
    delete env.OPENROUTER_API_KEY; // This provider never needs the other provider's credential.
    this.child = spawn('python3', ['-u', script], { cwd: root, env, detached, stdio: ['pipe', 'pipe', 'pipe'] });
    this.child.stdout.setEncoding('utf8');
    this.child.stdout.on('data', (chunk: string) => this.receive(chunk));
    // The protocol reports actionable errors on stdout. Drain stderr without
    // exposing command output or credentials in unrelated UI error messages.
    this.child.stderr.resume();
    this.child.stdin.on('error', () => this.fail(new Error('The local GLM helper connection closed.')));
    this.child.on('error', () => this.fail(new Error('The local GLM helper could not start. Check Python and the glm_setup installation.')));
    this.exited = new Promise((resolveExit) => {
      this.child.once('close', () => {
        this.fail(new Error('The local GLM helper stopped. Retry the action after checking its status.'));
        resolveExit();
      });
    });
  }

  get isClosed() { return this.closed; }

  request(method: string, params: Record<string, unknown> = {}, onEvent?: (message: RpcMessage) => void, timeoutMs = 60_000) {
    if (this.closed) return Promise.reject(new Error('The local GLM helper is closed.'));
    const id = randomUUID();
    const line = `${JSON.stringify({ id, method, params })}\n`;
    if (Buffer.byteLength(line) > MAX_LINE_BYTES) return Promise.reject(new Error('This request exceeds the local GLM message-size limit. Send a shorter prompt.'));
    return new Promise<unknown>((resolveRequest, rejectRequest) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rejectRequest(new Error('The local GLM helper timed out. Check the AWS status before retrying.'));
      }, timeoutMs);
      timer.unref();
      this.pending.set(id, { resolve: resolveRequest, reject: rejectRequest, onEvent, timer });
      this.child.stdin.write(line, (error) => {
        if (error) this.fail(new Error('The local GLM helper connection closed.'));
      });
    });
  }

  stop(signal: NodeJS.Signals = 'SIGINT') {
    if (this.stopPromise) return this.stopPromise;
    if (this.detached) {
      // Even protocol failure must not kill an in-flight paid launch. EOF asks
      // the AWS controller to save ownership and finish its cleanup handoff.
      this.release();
      return Promise.resolve();
    }
    this.stopPromise = (async () => {
      if (this.child.exitCode === null && this.child.signalCode === null) this.child.kill(signal);
      const timer = setTimeout(() => {
        if (this.child.exitCode === null && this.child.signalCode === null) this.child.kill('SIGKILL');
      }, 15_000);
      timer.unref();
      await this.exited;
      clearTimeout(timer);
    })();
    return this.stopPromise;
  }

  release() {
    // AWS may be finishing run-instances when the app exits. Its controller
    // persists ownership and arranges cleanup; never kill it during that gap.
    this.child.stdin.end();
    this.child.stdout.destroy();
    this.child.stderr.destroy();
    this.child.unref();
  }

  private receive(chunk: string) {
    this.buffer += chunk;
    if (Buffer.byteLength(this.buffer) > MAX_LINE_BYTES && !this.buffer.includes('\n')) {
      this.fail(new Error('The GLM helper exceeded the response-size limit.'));
      void this.stop();
      return;
    }
    let newline: number;
    while ((newline = this.buffer.indexOf('\n')) >= 0) {
      const line = this.buffer.slice(0, newline);
      this.buffer = this.buffer.slice(newline + 1);
      if (!line.trim()) continue;
      if (Buffer.byteLength(line) > MAX_LINE_BYTES) {
        this.fail(new Error('The GLM helper exceeded the response-size limit.'));
        void this.stop();
        return;
      }
      let message: RpcMessage;
      try {
        const parsed: unknown = JSON.parse(line);
        if (!isRecord(parsed) || typeof parsed.id !== 'string' || typeof parsed.event !== 'string') throw new Error();
        message = parsed as RpcMessage;
      } catch {
        this.fail(new Error('The local GLM helper returned an invalid response.'));
        void this.stop();
        return;
      }
      const pending = this.pending.get(message.id);
      if (!pending) continue;
      if (message.event === 'error' || message.event === 'result' || message.event === 'done') {
        this.pending.delete(message.id);
        clearTimeout(pending.timer);
        if (message.event === 'error') pending.reject(new Error(typeof message.error === 'string' ? message.error.slice(0, 4000) : 'The GLM operation failed.'));
        else {
          if (message.event === 'done') pending.onEvent?.(message);
          pending.resolve(message.data);
        }
      } else {
        try { pending.onEvent?.(message); }
        catch (error) {
          this.pending.delete(message.id);
          clearTimeout(pending.timer);
          pending.reject(error instanceof Error ? error : new Error('Invalid GLM stream event.'));
          void this.stop();
        }
      }
    }
  }

  private fail(error: Error) {
    this.closed = true;
    for (const request of this.pending.values()) {
      clearTimeout(request.timer);
      request.reject(error);
    }
    this.pending.clear();
  }
}

export class PythonGlmBackend implements GlmBackend {
  readonly workspace: string;
  private aws?: JsonLineWorker;
  private readonly chats = new Map<string, JsonLineWorker>();
  private activeChat?: { worker?: JsonLineWorker; controller: AbortController };
  private closed = false;

  constructor(private readonly root = join(homedir(), 'glm_setup')) {
    this.workspace = join(root, 'sandbox');
  }

  private control() {
    if (this.closed) throw new Error('Router Desk is closing.');
    if (!this.aws || this.aws.isClosed) this.aws = new JsonLineWorker(join(this.root, 'scripts/router_desk_aws.py'), this.root, true);
    return this.aws;
  }

  private async command(method: 'status' | 'start' | 'stop', params: Record<string, unknown> = {}) {
    return validateSnapshot(await this.control().request(method, params));
  }
  status(options: { refresh?: boolean } = {}) { return this.command('status', options.refresh ? { refresh: true } : {}); }
  start() { return this.command('start'); }
  async stop() {
    this.activeChat?.controller.abort();
    return this.command('stop');
  }

  async chat(input: GlmChatInput, onEvent: (event: GlmChatEvent) => void, signal: AbortSignal) {
    if (this.closed) throw new Error('Router Desk is closing.');
    if (this.activeChat) throw new Error('GLM is already answering another message. Wait for it to finish or stop that response.');
    const controller = new AbortController();
    const active = { controller, worker: undefined as JsonLineWorker | undefined };
    this.activeChat = active;
    const abort = () => controller.abort();
    controller.signal.addEventListener('abort', () => { if (active.worker) void active.worker.stop(); }, { once: true });
    signal.addEventListener('abort', abort, { once: true });
    try {
      if (signal.aborted) throw new Error('The response was stopped.');
      const status = await this.status();
      if (status.resourceUsage !== 'active' || !hasFreshGlmResources(status) || status.lastResourceError || status.resourceSummary?.instances !== 1 || !status.resourceSummary.instanceStates.includes('running')) {
        throw new Error('AWS resource status is not currently confirmed for one running GLM server. Check AWS now and wait until it is ready before sending a message.');
      }
      if (status.phase !== 'ready' || !status.endpoint) throw new Error('Start AWS and wait until GLM is ready before sending a message.');
      if (controller.signal.aborted || signal.aborted) throw new Error('The response was stopped.');
      const endpoint = new URL(status.endpoint);
      if (endpoint.protocol !== 'http:' || endpoint.hostname !== '127.0.0.1' || endpoint.username || endpoint.password || endpoint.pathname !== '/' || endpoint.search || endpoint.hash) {
        throw new Error('The owned AWS session did not provide a valid local endpoint.');
      }
      let worker = this.chats.get(input.chatId);
      if (!worker || worker.isClosed) {
        if (this.chats.size >= MAX_CHAT_WORKERS) {
          const oldest = this.chats.entries().next().value;
          if (oldest) { this.chats.delete(oldest[0]); await oldest[1].stop(); }
        }
        worker = new JsonLineWorker(join(this.root, 'scripts/router_desk_chat.py'), this.root);
        this.chats.set(input.chatId, worker);
      }
      active.worker = worker;
      if (controller.signal.aborted) throw new Error('The response was stopped.');
      await worker.request('chat', { ...input, baseUrl: status.endpoint }, (message) => onEvent(validateChatEvent(message)), 30 * 60_000);
    } catch (error) {
      if (active.worker) {
        await active.worker.stop();
        this.chats.delete(input.chatId);
      }
      throw error;
    } finally {
      signal.removeEventListener('abort', abort);
      if (controller.signal.aborted && active.worker) {
        await active.worker.stop();
        this.chats.delete(input.chatId);
      }
      if (this.activeChat === active) this.activeChat = undefined;
    }
  }

  async close() {
    if (this.closed) return;
    this.closed = true;
    this.activeChat?.controller.abort();
    await Promise.all([...this.chats.values()].map((worker) => worker.stop()));
    this.chats.clear();
    if (this.aws && !this.aws.isClosed) {
      try { await this.aws.request('shutdown', {}, undefined, 30_000); }
      finally { this.aws.release(); }
    }
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

export function hasFreshGlmResources(value: Pick<GlmSnapshot, 'resourcesCheckedAt'>, now = Date.now()) {
  const checked = typeof value.resourcesCheckedAt === 'string' ? Date.parse(value.resourcesCheckedAt) : NaN;
  return Number.isFinite(checked) && checked <= now && now - checked < GLM_RESOURCE_FRESHNESS_MS;
}

export function validateSnapshot(value: unknown, now = Date.now()): GlmSnapshot {
  const phases = ['stopped', 'checking', 'starting', 'booting', 'loading', 'ready', 'stopping', 'error'];
  if (!isRecord(value) || !phases.includes(String(value.phase)) || typeof value.detail !== 'string' || typeof value.canStart !== 'boolean' || typeof value.canStop !== 'boolean' || typeof value.workspace !== 'string' || !Array.isArray(value.logs) || !value.logs.every((line) => typeof line === 'string') ||
      !['active', 'cleanup', 'none', 'unknown'].includes(String(value.resourceUsage)) ||
      (value.resourcesCheckedAt !== null && typeof value.resourcesCheckedAt !== 'string') ||
      typeof value.resourceScope !== 'string' || typeof value.isRefreshing !== 'boolean' ||
      (value.lastResourceError !== null && typeof value.lastResourceError !== 'string') ||
      !validResourceSummary(value.resourceSummary)) {
    throw new Error('The AWS helper returned an invalid status.');
  }
  const snapshot = value as GlmSnapshot;
  const summary = snapshot.resourceSummary;
  const consistent = summary !== null && summary.instanceStates.length === summary.instances && (
    snapshot.resourceUsage === 'active' ? summary.instances > 0 :
      snapshot.resourceUsage === 'cleanup' ? summary.instances === 0 && (summary.volumes + summary.securityGroups + summary.keyPairs) > 0 :
        snapshot.resourceUsage === 'none' ? summary.instances + summary.volumes + summary.securityGroups + summary.keyPairs === 0 : false
  );
  if (!consistent || !hasFreshGlmResources(snapshot, now) || snapshot.lastResourceError !== null || snapshot.resourceUsage === 'unknown') {
    return {
      ...snapshot,
      resourceUsage: 'unknown',
      canStart: false,
      endpoint: null,
      ...(snapshot.phase === 'ready' ? { phase: 'checking', detail: 'A fresh AWS resource check is needed before chat can resume.' } : {}),
    };
  }
  return snapshot;
}

function validResourceSummary(value: unknown): value is GlmResourceSummary | null {
  if (value === null) return true;
  if (!isRecord(value)) return false;
  return ['instances', 'volumes', 'securityGroups', 'keyPairs'].every((key) => Number.isSafeInteger(value[key]) && (value[key] as number) >= 0) &&
    Array.isArray(value.instanceStates) && value.instanceStates.every((state) => typeof state === 'string' && ['pending', 'running', 'stopping', 'stopped', 'shutting-down', 'terminated'].includes(state));
}

function validateChatEvent(message: RpcMessage): GlmChatEvent {
  if (message.event === 'done') return { event: 'done', data: message.data };
  if ((message.event === 'text' || message.event === 'activity') && typeof message.text === 'string') return { event: message.event, text: message.text };
  if ((message.event === 'tool' || message.event === 'tool_result') && typeof message.toolCallId === 'string' && typeof message.name === 'string' && /^[a-z_]{1,64}$/.test(message.name)) {
    return message.event === 'tool'
      ? { event: 'tool', toolCallId: message.toolCallId, name: message.name, arguments: message.arguments }
      : { event: 'tool_result', toolCallId: message.toolCallId, name: message.name, result: message.result };
  }
  throw new Error('The GLM helper returned an invalid stream event.');
}
