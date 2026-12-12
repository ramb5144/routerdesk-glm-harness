import { createHash, randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import {
  chmod,
  lstat,
  mkdir,
  readFile,
  readdir,
  realpath,
  rename,
  stat,
  unlink,
  writeFile,
} from 'node:fs/promises';
import { basename, dirname, isAbsolute, join, normalize, relative, resolve, sep } from 'node:path';
import { nativeToolInputSchemas, readOnlyNativeTools } from '../src/agent-tools';
import type { NativeToolName, NativeToolResult } from '../src/agent-tools';
import type { NativeToolRequest, WorkspaceGrant } from '../src/native-api';

const MAX_PATH_LENGTH = 4_096;
const MAX_READ_BYTES = 256 * 1_024;
const MAX_READ_LINES = 2_000;
const MAX_LIST_ENTRIES = 1_000;
const MAX_SEARCH_BYTES = 256 * 1_024;
const MAX_TERMINAL_BYTES = 512 * 1_024;
const SKIPPED_DIRECTORIES = new Set(['.git', 'node_modules', 'dist', 'dist-electron', 'release']);
const activeProcessGroups = new Set<number>();

export type ApprovalRequest = {
  title: string;
  message: string;
  detail: string;
  actionLabel: string;
  destructive?: boolean;
};

type WorkspaceRecord = WorkspaceGrant & { canonicalPath: string };

export class WorkspaceManager {
  private workspaces: WorkspaceRecord[] = [];

  constructor(
    private readonly storagePath: string,
    private readonly credentialPath: string,
  ) {}

  async load() {
    try {
      const parsed = JSON.parse(await readFile(this.storagePath, 'utf8')) as { paths?: unknown };
      if (!Array.isArray(parsed.paths)) return;

      for (const value of parsed.paths) {
        if (typeof value !== 'string') continue;
        try {
          await this.addCanonicalPath(value, false);
        } catch {
          // A removed or inaccessible folder is omitted on the next launch.
        }
      }
    } catch {
      // First launch has no workspace store.
    }
  }

  list(): WorkspaceGrant[] {
    return this.workspaces.map(({ id, name, path }) => ({ id, name, path }));
  }

  async add(paths: string[]) {
    for (const path of paths) await this.addCanonicalPath(path, false);
    await this.persist();
    return this.list();
  }

  async remove(id: string) {
    this.workspaces = this.workspaces.filter((workspace) => workspace.id !== id);
    await this.persist();
    return this.list();
  }

  get(id: string) {
    const workspace = this.workspaces.find((candidate) => candidate.id === id);
    if (!workspace) throw new Error('That workspace is no longer granted.');
    return workspace;
  }

  getCredentialPath() {
    return this.credentialPath;
  }

  private async addCanonicalPath(path: string, persist = true) {
    const canonicalPath = await realpath(path);
    const details = await stat(canonicalPath);
    if (!details.isDirectory()) throw new Error('Only folders can be added as workspaces.');
    if (this.workspaces.some((workspace) => workspace.canonicalPath === canonicalPath)) return;

    this.workspaces.push({
      id: createHash('sha256').update(canonicalPath).digest('hex').slice(0, 16),
      name: basename(canonicalPath) || canonicalPath,
      path: canonicalPath,
      canonicalPath,
    });
    if (persist) await this.persist();
  }

  private async persist() {
    await mkdir(dirname(this.storagePath), { recursive: true });
    const temporaryPath = `${this.storagePath}.${process.pid}.${randomUUID()}.tmp`;
    await writeFile(
      temporaryPath,
      `${JSON.stringify({ paths: this.workspaces.map((workspace) => workspace.path) }, null, 2)}\n`,
      { mode: 0o600 },
    );
    await rename(temporaryPath, this.storagePath);
    await chmod(this.storagePath, 0o600);
  }
}

export class NativeToolExecutor {
  private readonly calls = new Map<
    string,
    { requestHash: string; promise: Promise<NativeToolResult> }
  >();

  constructor(
    private readonly workspaces: WorkspaceManager,
    private readonly approve: (request: ApprovalRequest) => Promise<boolean>,
  ) {}

  execute(request: NativeToolRequest): Promise<NativeToolResult> {
    if (!request.toolCallId || request.toolCallId.length > 200) {
      return Promise.resolve(failure('Invalid tool call identifier.'));
    }

    const requestHash = createHash('sha256')
      .update(JSON.stringify({ toolName: request.toolName, input: request.input }))
      .digest('hex');
    const previous = this.calls.get(request.toolCallId);
    if (previous) {
      return previous.requestHash === requestHash
        ? previous.promise
        : Promise.resolve(failure('A tool call identifier cannot be reused with different input.'));
    }

    const promise = this.executeOnce(request).catch((error: unknown) =>
      failure(safeError(error)),
    );
    this.calls.set(request.toolCallId, { requestHash, promise });
    if (this.calls.size > 500) this.calls.delete(this.calls.keys().next().value as string);
    return promise;
  }

  private async executeOnce(request: NativeToolRequest): Promise<NativeToolResult> {
    const schema = nativeToolInputSchemas[request.toolName];
    if (!schema) return failure('Unknown local tool.');
    const parsed = schema.safeParse(request.input);
    if (!parsed.success) return failure('The model supplied invalid tool input.');

    switch (request.toolName) {
      case 'list_files':
        return this.listFiles(parsed.data as typeof nativeToolInputSchemas.list_files._output);
      case 'read_file':
        return this.readTextFile(parsed.data as typeof nativeToolInputSchemas.read_file._output);
      case 'search_files':
        return this.searchFiles(parsed.data as typeof nativeToolInputSchemas.search_files._output);
      case 'write_file':
        return this.writeTextFile(parsed.data as typeof nativeToolInputSchemas.write_file._output);
      case 'edit_file':
        return this.editTextFile(parsed.data as typeof nativeToolInputSchemas.edit_file._output);
      case 'make_directory':
        return this.makeDirectory(parsed.data as typeof nativeToolInputSchemas.make_directory._output);
      case 'run_terminal':
        return this.runTerminal(parsed.data as typeof nativeToolInputSchemas.run_terminal._output);
      default:
        return failure('Unknown local tool.');
    }
  }

  private async listFiles(input: typeof nativeToolInputSchemas.list_files._output) {
    const target = await this.resolveExisting(input.workspaceId, input.path, 'directory');
    const lines: string[] = [];
    let truncated = false;

    const walk = async (directory: string, prefix: string, depth: number): Promise<void> => {
      if (depth > (input.maxDepth ?? 2) || truncated) return;
      const entries = await readdir(directory, { withFileTypes: true });
      entries.sort((a, b) => a.name.localeCompare(b.name));
      for (const entry of entries) {
        if (lines.length >= MAX_LIST_ENTRIES) {
          truncated = true;
          return;
        }
        const relativePath = prefix ? `${prefix}/${entry.name}` : entry.name;
        if (entry.isSymbolicLink()) {
          lines.push(`${relativePath} [symlink skipped]`);
          continue;
        }
        if (entry.isDirectory()) {
          const skipped = SKIPPED_DIRECTORIES.has(entry.name);
          lines.push(`${relativePath}/` + (skipped ? ' [contents skipped]' : ''));
          if (!skipped) await walk(join(directory, entry.name), relativePath, depth + 1);
        } else if (entry.isFile()) {
          lines.push(relativePath);
        }
      }
    };

    await walk(target, '', 1);
    return success(`Listed ${lines.length} entries.`, lines.join('\n'), input.path, truncated);
  }

  private async readTextFile(input: typeof nativeToolInputSchemas.read_file._output) {
    const target = await this.resolveExisting(input.workspaceId, input.path, 'file');
    if (this.isCredentialPath(target)) throw new Error('Router Desk’s saved API key cannot be read by models.');

    if (looksSensitive(input.path)) {
      const approved = await this.approve({
        title: 'Share a sensitive-looking file?',
        message: input.path,
        detail: 'If allowed, this file’s contents will be sent to the selected model through OpenRouter.',
        actionLabel: 'Read and share',
        destructive: true,
      });
      if (!approved) return failure('The user denied access to this sensitive-looking file.');
    }

    if ((await stat(target)).size > 2 * 1_024 * 1_024) {
      throw new Error('read_file only supports text files up to 2 MiB. Read a smaller generated excerpt instead.');
    }
    const raw = await readFile(target);
    if (raw.includes(0)) throw new Error('Binary files are not supported by read_file.');
    const hash = sha256(raw);
    const text = raw.toString('utf8');
    const lines = text.split(/\r?\n/);
    const startIndex = Math.max(0, (input.startLine ?? 1) - 1);
    const requestedEnd = Math.min(lines.length, input.endLine ?? startIndex + MAX_READ_LINES);
    const selected = lines.slice(startIndex, Math.min(requestedEnd, startIndex + MAX_READ_LINES));
    let content = selected
      .map((line, index) => `${String(startIndex + index + 1).padStart(5, ' ')} | ${line}`)
      .join('\n');
    let truncated = requestedEnd < lines.length || selected.length < requestedEnd - startIndex;
    if (Buffer.byteLength(content) > MAX_READ_BYTES) {
      content = Buffer.from(content).subarray(0, MAX_READ_BYTES).toString('utf8');
      truncated = true;
    }

    return {
      ...success(`Read lines ${startIndex + 1}-${startIndex + selected.length}.`, content, input.path, truncated),
      contentHash: hash,
    };
  }

  private async searchFiles(input: typeof nativeToolInputSchemas.search_files._output) {
    const target = await this.resolveExisting(input.workspaceId, input.path);
    if (this.isCredentialPath(target)) throw new Error('Router Desk’s saved API key cannot be searched by models.');
    if (looksSensitive(input.path)) {
      const approved = await this.approve({
        title: 'Search a sensitive-looking file?',
        message: input.path,
        detail: 'Matching lines will be sent to the selected model through OpenRouter.',
        actionLabel: 'Search and share',
        destructive: true,
      });
      if (!approved) return failure('The user denied access to this sensitive-looking file.');
    }
    const args = [
      '--line-number',
      '--column',
      '--color',
      'never',
      '--hidden',
      '--fixed-strings',
      '--glob',
      '!.git/**',
      '--glob',
      '!node_modules/**',
      '--glob',
      '!.env',
      '--glob',
      '!.env.*',
      '--glob',
      '!**/.env',
      '--glob',
      '!**/.env.*',
      '--glob',
      '!**/.npmrc',
      '--glob',
      '!**/id_rsa',
      '--glob',
      '!**/id_ed25519',
      '--glob',
      '!**/*.pem',
      '--glob',
      '!**/*.key',
    ];
    if (input.glob) args.push('--glob', input.glob);
    args.push('--', input.query, target);

    const result = await collectProcess('rg', args, dirname(target), 15_000, MAX_SEARCH_BYTES);
    if (result.spawnError === 'ENOENT') return this.searchFilesFallback(input, target);
    if (result.exitCode !== 0 && result.exitCode !== 1) {
      throw new Error(result.stderr.trim() || `Search exited with code ${result.exitCode}.`);
    }
    const content = relativizeSearchOutput(result.stdout, this.workspaces.get(input.workspaceId).canonicalPath);
    const matches = content ? content.split('\n').length : 0;
    return success(
      matches ? `Found ${matches} matching lines.` : 'No matches found.',
      content,
      input.path,
      result.truncated,
    );
  }

  private async searchFilesFallback(
    input: typeof nativeToolInputSchemas.search_files._output,
    target: string,
  ) {
    const files: string[] = [];
    const targetStat = await stat(target);
    const collect = async (current: string): Promise<void> => {
      if (files.length >= 500) return;
      const currentStat = await lstat(current);
      if (currentStat.isSymbolicLink()) return;
      if (currentStat.isFile()) {
        files.push(current);
        return;
      }
      if (!currentStat.isDirectory()) return;
      for (const entry of await readdir(current, { withFileTypes: true })) {
        if (entry.isDirectory() && SKIPPED_DIRECTORIES.has(entry.name)) continue;
        if (entry.isSymbolicLink()) continue;
        await collect(join(current, entry.name));
      }
    };
    if (targetStat.isFile()) files.push(target); else await collect(target);

    const root = this.workspaces.get(input.workspaceId).canonicalPath;
    const matches: string[] = [];
    for (const file of files) {
      if (matches.length >= 500) break;
      if (this.isCredentialPath(file) || looksSensitive(relative(root, file))) continue;
      if (input.glob && !simpleGlobMatch(relative(root, file), input.glob)) continue;
      let contents: Buffer;
      try {
        contents = await readFile(file);
      } catch {
        continue;
      }
      if (contents.length > MAX_READ_BYTES || contents.includes(0)) continue;
      contents.toString('utf8').split(/\r?\n/).forEach((line, index) => {
        if (matches.length < 500 && line.includes(input.query)) {
          matches.push(`${relative(root, file)}:${index + 1}: ${line}`);
        }
      });
    }
    let content = matches.join('\n');
    const truncated = Buffer.byteLength(content) > MAX_SEARCH_BYTES || matches.length >= 500;
    if (Buffer.byteLength(content) > MAX_SEARCH_BYTES) {
      content = Buffer.from(content).subarray(0, MAX_SEARCH_BYTES).toString('utf8');
    }
    return success(
      matches.length ? `Found ${matches.length} matching lines.` : 'No matches found.',
      content,
      input.path,
      truncated,
    );
  }

  private async writeTextFile(input: typeof nativeToolInputSchemas.write_file._output) {
    const target = await this.resolveWritable(input.workspaceId, input.path);
    if (this.isCredentialPath(target)) throw new Error('Router Desk’s saved API key cannot be changed by models.');
    let existingMode = 0o644;
    let exists = false;
    try {
      const current = await readFile(target);
      existingMode = (await stat(target)).mode & 0o777;
      exists = true;
      if (!input.expectedHash || sha256(current) !== input.expectedHash) {
        throw new Error('The file changed or was not read first. Read it again before replacing it.');
      }
    } catch (error) {
      if (safeErrorCode(error) !== 'ENOENT') throw error;
    }

    const contentHash = sha256(Buffer.from(input.content));
    const approved = await this.approve({
      title: exists ? 'Replace this file?' : 'Create this file?',
      message: input.path,
      detail: `${Buffer.byteLength(input.content).toLocaleString()} bytes · SHA-256 ${contentHash}\n\n${preview(input.content)}`,
      actionLabel: exists ? 'Replace file' : 'Create file',
      destructive: true,
    });
    if (!approved) return failure('The user denied this file write.');

    await this.resolveWritable(input.workspaceId, input.path);
    await mkdir(dirname(target), { recursive: true });
    await atomicWrite(target, input.content, existingMode);
    return { ...success(`${exists ? 'Replaced' : 'Created'} ${input.path}.`, undefined, input.path), contentHash };
  }

  private async editTextFile(input: typeof nativeToolInputSchemas.edit_file._output) {
    const target = await this.resolveExisting(input.workspaceId, input.path, 'file');
    if (this.isCredentialPath(target)) throw new Error('Router Desk’s saved API key cannot be changed by models.');
    const current = await readFile(target, 'utf8');
    if (sha256(Buffer.from(current)) !== input.expectedHash) {
      throw new Error('The file changed since it was read. Read it again before editing.');
    }
    const matches = current.split(input.oldText).length - 1;
    if (matches === 0) throw new Error('The exact old text was not found.');
    if (!input.replaceAll && matches !== 1) {
      throw new Error(`The old text matched ${matches} times; make the edit more specific.`);
    }
    const next = input.replaceAll
      ? current.split(input.oldText).join(input.newText)
      : current.replace(input.oldText, input.newText);
    if (Buffer.byteLength(next) > 1_048_576) throw new Error('The edited file would exceed 1 MiB.');
    const nextHash = sha256(Buffer.from(next));
    const approved = await this.approve({
      title: 'Apply this file edit?',
      message: input.path,
      detail: `${matches} replacement${matches === 1 ? '' : 's'} · resulting SHA-256 ${nextHash}\n\nOLD\n${preview(input.oldText)}\n\nNEW\n${preview(input.newText)}`,
      actionLabel: 'Apply edit',
      destructive: true,
    });
    if (!approved) return failure('The user denied this file edit.');

    const rechecked = await readFile(await this.resolveExisting(input.workspaceId, input.path, 'file'));
    if (sha256(rechecked) !== input.expectedHash) throw new Error('The file changed while awaiting approval.');
    const mode = (await stat(target)).mode & 0o777;
    await atomicWrite(target, next, mode);
    return { ...success(`Edited ${input.path}.`, undefined, input.path), contentHash: nextHash };
  }

  private async makeDirectory(input: typeof nativeToolInputSchemas.make_directory._output) {
    const target = await this.resolveWritable(input.workspaceId, input.path);
    const approved = await this.approve({
      title: 'Create this directory?',
      message: input.path,
      detail: `Workspace: ${this.workspaces.get(input.workspaceId).path}`,
      actionLabel: 'Create directory',
    });
    if (!approved) return failure('The user denied this directory creation.');
    await this.resolveWritable(input.workspaceId, input.path);
    await mkdir(target, { recursive: true });
    return success(`Created ${input.path}.`, undefined, input.path);
  }

  private async runTerminal(input: typeof nativeToolInputSchemas.run_terminal._output) {
    const cwd = await this.resolveExisting(input.workspaceId, input.cwd, 'directory');
    const result = await collectProcess(
      '/bin/zsh',
      ['-lc', input.command],
      cwd,
      (input.timeoutSeconds ?? 120) * 1_000,
      MAX_TERMINAL_BYTES,
      sanitizedEnvironment(),
      true,
    );
    const sections = [
      result.stdout && `stdout:\n${result.stdout}`,
      result.stderr && `stderr:\n${result.stderr}`,
    ].filter(Boolean);
    const ok = result.exitCode === 0 && !result.timedOut;
    return {
      ok,
      summary: result.timedOut
        ? `Command timed out after ${input.timeoutSeconds ?? 120} seconds.`
        : `Command exited with code ${result.exitCode ?? 'unknown'}.`,
      content: sections.join('\n\n') || '(no output)',
      path: input.cwd,
      truncated: result.truncated,
      exitCode: result.exitCode,
    };
  }

  private async resolveExisting(
    workspaceId: string,
    inputPath: string,
    kind?: 'file' | 'directory',
  ) {
    const { workspace, target, parts } = this.lexicalTarget(workspaceId, inputPath);
    await rejectSymlinkComponents(workspace.canonicalPath, parts);
    const canonicalTarget = await realpath(target);
    assertContained(workspace.canonicalPath, canonicalTarget);
    const details = await stat(canonicalTarget);
    if (kind === 'file' && !details.isFile()) throw new Error('The requested path is not a regular file.');
    if (kind === 'directory' && !details.isDirectory()) throw new Error('The requested path is not a directory.');
    if (!details.isFile() && !details.isDirectory()) throw new Error('Special files cannot be accessed.');
    return canonicalTarget;
  }

  private async resolveWritable(workspaceId: string, inputPath: string) {
    const { workspace, target, parts } = this.lexicalTarget(workspaceId, inputPath);
    if (parts.length === 0) throw new Error('The workspace root cannot be replaced.');
    await rejectSymlinkComponents(workspace.canonicalPath, parts);

    let ancestor = target;
    for (;;) {
      try {
        const canonicalAncestor = await realpath(ancestor);
        assertContained(workspace.canonicalPath, canonicalAncestor);
        break;
      } catch (error) {
        if (safeErrorCode(error) !== 'ENOENT') throw error;
        const parent = dirname(ancestor);
        if (parent === ancestor) throw error;
        ancestor = parent;
      }
    }
    return target;
  }

  private lexicalTarget(workspaceId: string, inputPath: string) {
    if (!inputPath || inputPath.length > MAX_PATH_LENGTH || inputPath.includes('\0')) {
      throw new Error('Invalid path.');
    }
    const workspace = this.workspaces.get(workspaceId);
    const normalized = isAbsolute(inputPath)
      ? relative(workspace.canonicalPath, resolve(inputPath)) || '.'
      : normalize(inputPath);
    if (normalized === '..' || normalized.startsWith(`..${sep}`)) {
      throw new Error('The path leaves the granted workspace.');
    }
    const parts = normalized === '.' ? [] : normalized.split(sep).filter(Boolean);
    const target = resolve(workspace.canonicalPath, normalized);
    assertContained(workspace.canonicalPath, target);
    return { workspace, target, parts };
  }

  private isCredentialPath(path: string) {
    return resolve(path) === resolve(this.workspaces.getCredentialPath());
  }
}

async function rejectSymlinkComponents(root: string, parts: string[]) {
  let current = root;
  for (const part of parts) {
    current = join(current, part);
    try {
      if ((await lstat(current)).isSymbolicLink()) {
        throw new Error('Symbolic links are not followed by local tools.');
      }
    } catch (error) {
      if (safeErrorCode(error) === 'ENOENT') return;
      throw error;
    }
  }
}

function assertContained(root: string, target: string) {
  const result = relative(root, target);
  if (result === '..' || result.startsWith(`..${sep}`) || isAbsolute(result)) {
    throw new Error('The path leaves the granted workspace.');
  }
}

async function atomicWrite(path: string, content: string, mode: number) {
  const temporaryPath = join(dirname(path), `.${basename(path)}.${process.pid}.${randomUUID()}.tmp`);
  try {
    await writeFile(temporaryPath, content, { flag: 'wx', mode });
    await rename(temporaryPath, path);
    await chmod(path, mode);
  } catch (error) {
    await unlink(temporaryPath).catch(() => undefined);
    throw error;
  }
}

function collectProcess(
  executable: string,
  args: string[],
  cwd: string,
  timeoutMs: number,
  maxBytes: number,
  env: NodeJS.ProcessEnv = process.env,
  detached = false,
) {
  return new Promise<{
    stdout: string;
    stderr: string;
    exitCode: number | null;
    truncated: boolean;
    timedOut: boolean;
    spawnError?: string;
  }>((resolveResult) => {
    const child = spawn(executable, args, { cwd, env, detached, stdio: ['ignore', 'pipe', 'pipe'] });
    if (detached && child.pid) activeProcessGroups.add(child.pid);
    const stdout: Buffer[] = [];
    const stderr: Buffer[] = [];
    let captured = 0;
    let truncated = false;
    let timedOut = false;
    let settled = false;

    const capture = (chunks: Buffer[], chunk: Buffer) => {
      const remaining = Math.max(0, maxBytes - captured);
      if (remaining > 0) chunks.push(chunk.subarray(0, remaining));
      captured += Math.min(chunk.length, remaining);
      if (chunk.length > remaining) truncated = true;
    };
    child.stdout.on('data', (chunk: Buffer) => capture(stdout, chunk));
    child.stderr.on('data', (chunk: Buffer) => capture(stderr, chunk));

    const timer = setTimeout(() => {
      timedOut = true;
      terminateChild(child.pid, detached);
      setTimeout(() => terminateChild(child.pid, detached, 'SIGKILL'), 1_000).unref();
    }, timeoutMs);
    timer.unref();

    child.on('error', (error: NodeJS.ErrnoException) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (child.pid) activeProcessGroups.delete(child.pid);
      resolveResult({
        stdout: '',
        stderr: error.message,
        exitCode: null,
        truncated: false,
        timedOut: false,
        spawnError: error.code,
      });
    });
    child.on('close', (exitCode) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (child.pid) activeProcessGroups.delete(child.pid);
      resolveResult({
        stdout: Buffer.concat(stdout).toString('utf8'),
        stderr: Buffer.concat(stderr).toString('utf8'),
        exitCode,
        truncated,
        timedOut,
      });
    });
  });
}

function terminateChild(pid: number | undefined, detached: boolean, signal: NodeJS.Signals = 'SIGTERM') {
  if (!pid) return;
  try {
    process.kill(detached ? -pid : pid, signal);
  } catch {
    // It may already have exited.
  }
}

function sanitizedEnvironment(): NodeJS.ProcessEnv {
  const allow = ['HOME', 'USER', 'LOGNAME', 'PATH', 'SHELL', 'LANG', 'LC_ALL', 'TMPDIR', 'SSH_AUTH_SOCK'];
  const env: NodeJS.ProcessEnv = {};
  for (const key of allow) if (process.env[key]) env[key] = process.env[key];
  env.PATH ??= '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin';
  return env;
}

function looksSensitive(path: string) {
  const normalized = path.toLowerCase();
  return (
    /(^|\/)\.env($|\.)/.test(normalized) ||
    /(^|\/)(id_rsa|id_ed25519|credentials|\.npmrc)$/.test(normalized) ||
    normalized.endsWith('.pem') ||
    normalized.endsWith('.key')
  );
}

function preview(value: string) {
  return value.length > 8_000 ? `${value.slice(0, 8_000)}\n… (${value.length - 8_000} more characters)` : value;
}

function sha256(value: Buffer) {
  return createHash('sha256').update(value).digest('hex');
}

function safeError(error: unknown) {
  return error instanceof Error ? error.message : 'The local tool failed.';
}

function safeErrorCode(error: unknown) {
  return typeof error === 'object' && error && 'code' in error ? String(error.code) : '';
}

function success(
  summary: string,
  content?: string,
  path?: string,
  truncated = false,
): NativeToolResult {
  return { ok: true, summary, content, path, truncated };
}

function failure(summary: string): NativeToolResult {
  return { ok: false, summary };
}

function relativizeSearchOutput(output: string, root: string) {
  return output
    .split('\n')
    .filter(Boolean)
    .map((line) => (line.startsWith(`${root}${sep}`) ? line.slice(root.length + 1) : line))
    .join('\n');
}

function simpleGlobMatch(path: string, glob: string) {
  const escaped = glob.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*\*/g, '.*').replace(/\*/g, '[^/]*');
  return new RegExp(`^${escaped}$`).test(path.split(sep).join('/'));
}

export function isReadOnlyTool(toolName: NativeToolName) {
  return readOnlyNativeTools.has(toolName);
}

export function stopAllNativeProcesses() {
  for (const pid of activeProcessGroups) terminateChild(pid, true, 'SIGKILL');
  activeProcessGroups.clear();
}
