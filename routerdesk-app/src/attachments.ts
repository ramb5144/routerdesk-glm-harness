import type { FileUIPart } from 'ai';

export const maxAttachmentsPerMessage = 5;
export const maxAttachmentBytes = 10 * 1024 * 1024;
export const maxAttachmentBytesPerMessage = 20 * 1024 * 1024;
export const maxAttachmentBytesPerChat = 32 * 1024 * 1024;

const imageMediaTypes = new Set([
  'image/png',
  'image/jpeg',
  'image/webp',
  'image/gif',
]);

const documentMediaTypes = new Set([
  'application/pdf',
  'application/json',
  'application/javascript',
  'application/typescript',
  'application/xml',
  'text/csv',
  'text/html',
  'text/javascript',
  'text/markdown',
  'text/plain',
  'text/typescript',
  'text/xml',
]);

const codeExtensions = new Set([
  'c', 'cc', 'cpp', 'cs', 'css', 'go', 'h', 'hpp', 'html', 'java', 'js', 'jsx', 'kt',
  'md', 'mjs', 'php', 'py', 'rb', 'rs', 'sh', 'sql', 'swift', 'toml', 'ts', 'tsx',
  'txt', 'vue', 'xml', 'yaml', 'yml',
]);

export const attachmentAccept = [
  ...imageMediaTypes,
  'application/pdf',
  'text/*',
  'application/json',
  'application/javascript',
  'application/typescript',
  ...[...codeExtensions].map((extension) => `.${extension}`),
].join(',');

export type PendingAttachment = {
  id: string;
  part: FileUIPart;
  size: number;
};

export function mediaTypeForFile(file: File): string | undefined {
  const normalized = file.type.toLowerCase().split(';', 1)[0];
  if (isAllowedAttachmentMediaType(normalized)) return normalized;
  const extension = getExtension(file.name);
  if (!codeExtensions.has(extension)) return;
  if (extension === 'json') return 'application/json';
  if (extension === 'md') return 'text/markdown';
  if (extension === 'csv') return 'text/csv';
  if (extension === 'html') return 'text/html';
  if (extension === 'xml') return 'text/xml';
  if (extension === 'js' || extension === 'jsx' || extension === 'mjs') return 'text/javascript';
  if (extension === 'ts' || extension === 'tsx') return 'text/typescript';
  return 'text/plain';
}

export function validateSelectedFiles(files: File[], existing: PendingAttachment[]): string | undefined {
  if (existing.length + files.length > maxAttachmentsPerMessage) {
    return `Attach up to ${maxAttachmentsPerMessage} files per message.`;
  }
  const total = existing.reduce((sum, attachment) => sum + attachment.size, 0)
    + files.reduce((sum, file) => sum + file.size, 0);
  if (total > maxAttachmentBytesPerMessage) return 'Attachments can total up to 20 MB per message.';
  for (const file of files) {
    if (file.size > maxAttachmentBytes) return `${file.name} is larger than 10 MB.`;
    if (!mediaTypeForFile(file)) {
      return `${file.name} is not a supported image, PDF, text, or source-code file.`;
    }
  }
}

export async function createPendingAttachment(file: File): Promise<PendingAttachment> {
  const mediaType = mediaTypeForFile(file);
  if (!mediaType) throw new Error(`${file.name} is not a supported file.`);
  return {
    id: crypto.randomUUID(),
    size: file.size,
    part: {
      type: 'file',
      filename: file.name.slice(0, 180),
      mediaType,
      url: await readAsDataUrl(file, mediaType),
    },
  };
}

export function isImageAttachment(part: FileUIPart): boolean {
  return imageMediaTypes.has(part.mediaType.toLowerCase());
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.ceil(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(bytes >= 10 * 1024 * 1024 ? 0 : 1)} MB`;
}

export function validateChatAttachments(messages: unknown): string | undefined {
  if (!Array.isArray(messages)) return;
  let chatBytes = 0;
  for (const message of messages) {
    if (!isRecord(message) || message.role !== 'user' || !Array.isArray(message.parts)) continue;
    const fileParts = message.parts.filter((part) => isRecord(part) && part.type === 'file');
    if (fileParts.length > maxAttachmentsPerMessage) {
      return `A message can contain at most ${maxAttachmentsPerMessage} attachments.`;
    }
    let messageBytes = 0;
    for (const part of fileParts) {
      if (!isRecord(part) || typeof part.mediaType !== 'string' || typeof part.url !== 'string') {
        return 'An attachment is malformed.';
      }
      const mediaType = part.mediaType.toLowerCase();
      if (!isAllowedAttachmentMediaType(mediaType)) return 'An attachment type is not allowed.';
      if (typeof part.filename !== 'undefined' && (
        typeof part.filename !== 'string'
        || part.filename.length > 180
        || /[\x00-\x1f]/.test(part.filename)
      )) return 'An attachment filename is invalid.';
      const match = /^data:([^;,]+);base64,([A-Za-z0-9+/]*={0,2})$/.exec(part.url);
      if (!match || match[1].toLowerCase() !== mediaType) return 'Attachments must be local base64 files.';
      if (match[2].length % 4 !== 0) return 'An attachment contains invalid base64 data.';
      if (!hasExpectedSignature(mediaType, match[2])) return 'An attachment does not match its declared file type.';
      const bytes = Math.floor(match[2].length * 3 / 4) - (match[2].endsWith('==') ? 2 : match[2].endsWith('=') ? 1 : 0);
      if (bytes < 0 || bytes > maxAttachmentBytes) return 'An attachment is larger than 10 MB.';
      messageBytes += bytes;
      chatBytes += bytes;
    }
    if (messageBytes > maxAttachmentBytesPerMessage) return 'A message has more than 20 MB of attachments.';
  }
  if (chatBytes > maxAttachmentBytesPerChat) return 'This chat has more than 32 MB of attachments. Start a new chat to send more files.';
}

function isAllowedAttachmentMediaType(mediaType: string): boolean {
  return imageMediaTypes.has(mediaType)
    || documentMediaTypes.has(mediaType)
    || (mediaType.startsWith('text/') && mediaType !== 'text/html-svg');
}

function getExtension(filename: string) {
  return filename.toLowerCase().split('.').pop() ?? '';
}

function hasExpectedSignature(mediaType: string, base64: string): boolean {
  if (mediaType === 'application/pdf') return base64.startsWith('JVBERi0');
  if (mediaType === 'image/png') return base64.startsWith('iVBORw0KGgo');
  if (mediaType === 'image/jpeg') return base64.startsWith('/9j/');
  if (mediaType === 'image/gif') return base64.startsWith('R0lGOD');
  if (mediaType === 'image/webp') return base64.startsWith('UklGR');
  return true;
}

function readAsDataUrl(file: File, mediaType: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error(`Could not read ${file.name}.`));
    reader.onload = () => {
      if (typeof reader.result !== 'string') {
        reject(new Error(`Could not read ${file.name}.`));
        return;
      }
      const comma = reader.result.indexOf(',');
      resolve(`data:${mediaType};base64,${reader.result.slice(comma + 1)}`);
    };
    reader.readAsDataURL(file);
  });
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object';
}
