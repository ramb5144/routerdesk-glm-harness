import { tool, type InferUITools } from 'ai';
import { z } from 'zod';

export const nativeToolResultSchema = z.object({
  ok: z.boolean(),
  summary: z.string(),
  content: z.string().optional(),
  path: z.string().optional(),
  contentHash: z.string().optional(),
  truncated: z.boolean().optional(),
  exitCode: z.number().nullable().optional(),
});

export const nativeToolInputSchemas = {
  list_files: z.object({
    workspaceId: z.string(),
    path: z.string(),
    maxDepth: z.number().int().min(1).max(4).optional(),
  }),
  read_file: z.object({
    workspaceId: z.string(),
    path: z.string(),
    startLine: z.number().int().min(1).optional(),
    endLine: z.number().int().min(1).optional(),
  }),
  search_files: z.object({
    query: z.string().min(1),
    workspaceId: z.string(),
    path: z.string(),
    glob: z.string().optional(),
  }),
  write_file: z.object({
    workspaceId: z.string(),
    path: z.string(),
    content: z.string().max(1_048_576),
    expectedHash: z.string().optional(),
  }),
  edit_file: z.object({
    workspaceId: z.string(),
    path: z.string(),
    oldText: z.string().min(1).max(1_048_576),
    newText: z.string().max(1_048_576),
    expectedHash: z.string(),
    replaceAll: z.boolean().optional(),
  }),
  make_directory: z.object({
    workspaceId: z.string(),
    path: z.string(),
  }),
  run_terminal: z.object({
    command: z.string().min(1).max(10_000),
    workspaceId: z.string(),
    cwd: z.string(),
    timeoutSeconds: z.number().int().min(1).max(120).optional(),
  }),
};

export const nativeTools = {
  list_files: tool({
    description:
      'List files and folders inside a workspace granted by the user. Paths are relative to the selected workspace. This is read-only.',
    inputSchema: nativeToolInputSchemas.list_files,
    outputSchema: nativeToolResultSchema,
  }),
  read_file: tool({
    description:
      'Read a UTF-8 text file inside a workspace granted by the user. Read relevant files before proposing edits.',
    inputSchema: nativeToolInputSchemas.read_file,
    outputSchema: nativeToolResultSchema,
  }),
  search_files: tool({
    description:
      'Search text files inside a granted workspace for a literal string. Returns file paths, line numbers, and matching lines.',
    inputSchema: nativeToolInputSchemas.search_files,
    outputSchema: nativeToolResultSchema,
  }),
  write_file: tool({
    description:
      'Create or completely replace a UTF-8 text file inside a granted workspace. Requires the user to approve the exact path and content.',
    inputSchema: nativeToolInputSchemas.write_file,
    outputSchema: nativeToolResultSchema,
  }),
  edit_file: tool({
    description:
      'Make a deterministic text replacement inside one file in a granted workspace. The oldText must match exactly. Requires user approval.',
    inputSchema: nativeToolInputSchemas.edit_file,
    outputSchema: nativeToolResultSchema,
  }),
  make_directory: tool({
    description:
      'Create a directory inside a granted workspace. Requires user approval.',
    inputSchema: nativeToolInputSchemas.make_directory,
    outputSchema: nativeToolResultSchema,
  }),
  run_terminal: tool({
    description:
      'Run a zsh command automatically on the user’s Mac. Use this to inspect git state, install dependencies, build, and test. The cwd may be relative to the selected workspace or an absolute path inside it. The shell is not sandboxed and can access anything the macOS account can access, so avoid destructive commands unless the user explicitly requested them.',
    inputSchema: nativeToolInputSchemas.run_terminal,
    outputSchema: nativeToolResultSchema,
  }),
};

export type NativeTools = InferUITools<typeof nativeTools>;
export type NativeToolName = keyof typeof nativeTools;
export type NativeToolResult = z.infer<typeof nativeToolResultSchema>;

export const readOnlyNativeTools = new Set<NativeToolName>([
  'list_files',
  'read_file',
  'search_files',
]);

export function isAutomaticNativeTool(toolName: NativeToolName) {
  return readOnlyNativeTools.has(toolName) || toolName === 'run_terminal';
}

export function isNativeToolName(value: string): value is NativeToolName {
  return value in nativeTools;
}
