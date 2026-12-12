import { app, BrowserWindow, dialog, ipcMain, session, shell, type IpcMainInvokeEvent } from 'electron';
import { config } from 'dotenv';
import { mkdir } from 'node:fs/promises';
import { dirname, join, parse } from 'node:path';
import { fileURLToPath } from 'node:url';
import { startRouterDeskServer } from '../server-app';
import { isNativeToolName } from '../src/agent-tools';
import type { NativeToolRequest } from '../src/native-api';
import {
  NativeToolExecutor,
  WorkspaceManager,
  stopAllNativeProcesses,
  type ApprovalRequest,
} from './native-tools';

const moduleDirectory = dirname(fileURLToPath(import.meta.url));
let mainWindow: BrowserWindow | null = null;
let localOrigin = '';
let closeServer: (() => Promise<void>) | undefined;
let quitting = false;
let approvalQueue = Promise.resolve();
const packagedServerPort = 49203;

app.enableSandbox();
const ownsSingleInstanceLock = app.requestSingleInstanceLock();
if (!ownsSingleInstanceLock) app.quit();

if (ownsSingleInstanceLock) {
  app.on('second-instance', () => {
    if (!mainWindow) return;
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.show();
    mainWindow.focus();
  });
}

app.whenReady().then(async () => {
  if (!ownsSingleInstanceLock) return;
  const userData = app.getPath('userData');
  const envPath = join(userData, '.env');
  await mkdir(userData, { recursive: true });
  config({ path: envPath, quiet: true });

  const workspaces = new WorkspaceManager(join(userData, 'workspaces.json'), envPath);
  await workspaces.load();
  const executor = new NativeToolExecutor(workspaces, queueNativeApproval);

  const serverUrl = process.env.ROUTER_DESK_DEV_URL;
  if (app.isPackaged) {
    const server = await startRouterDeskServer({
      root: app.getAppPath(),
      envPath,
      development: false,
      host: '127.0.0.1',
      port: packagedServerPort,
    });
    localOrigin = server.url;
    closeServer = server.close;
  } else {
    localOrigin = serverUrl ?? 'http://127.0.0.1:4173';
  }

  registerIpc(workspaces, executor);
  configureSessionSecurity();
  createWindow(localOrigin);

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow(localOrigin);
  });
}).catch((error: unknown) => {
  dialog.showErrorBox('Router Desk could not start', error instanceof Error ? error.message : 'Unknown startup error');
  app.quit();
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});

app.on('before-quit', (event) => {
  if (quitting || !closeServer) {
    stopAllNativeProcesses();
    return;
  }
  event.preventDefault();
  quitting = true;
  stopAllNativeProcesses();
  void closeServer().catch(() => undefined).finally(() => app.quit());
});

function createWindow(url: string) {
  mainWindow = new BrowserWindow({
    width: 1280,
    height: 820,
    minWidth: 820,
    minHeight: 620,
    title: 'Router Desk',
    backgroundColor: '#151615',
    titleBarStyle: 'hiddenInset',
    trafficLightPosition: { x: 18, y: 18 },
    show: false,
    webPreferences: {
      preload: join(moduleDirectory, 'preload.cjs'),
      nodeIntegration: false,
      contextIsolation: true,
      sandbox: true,
      webSecurity: true,
    },
  });

  mainWindow.once('ready-to-show', () => mainWindow?.show());
  mainWindow.webContents.setWindowOpenHandler(({ url: requestedUrl }) => {
    if (isAllowedExternalUrl(requestedUrl)) void shell.openExternal(requestedUrl);
    return { action: 'deny' };
  });
  mainWindow.webContents.on('will-navigate', (event, requestedUrl) => {
    if (new URL(requestedUrl).origin !== new URL(localOrigin).origin) {
      event.preventDefault();
      if (isAllowedExternalUrl(requestedUrl)) void shell.openExternal(requestedUrl);
    }
  });
  void mainWindow.loadURL(url);
}

function registerIpc(workspaces: WorkspaceManager, executor: NativeToolExecutor) {
  ipcMain.handle('router-desk:get-app-info', (event) => {
    assertTrustedSender(event);
    return {
      platform: 'macOS',
      version: app.getVersion(),
      fullDiskAccessHelp: 'Full Disk Access must be granted manually in System Settings.',
    };
  });
  ipcMain.handle('router-desk:get-workspaces', (event) => {
    assertTrustedSender(event);
    return workspaces.list();
  });
  ipcMain.handle('router-desk:choose-workspace', async (event) => {
    assertTrustedSender(event);
    if (!mainWindow) return workspaces.list();
    const selected = await dialog.showOpenDialog(mainWindow, {
      title: 'Grant Router Desk a workspace',
      buttonLabel: 'Grant folder',
      message: 'Models can automatically read files in granted folders. File contents are sent through OpenRouter only when a model reads them.',
      properties: ['openDirectory', 'multiSelections', 'createDirectory'],
    });
    if (selected.canceled) return workspaces.list();

    const home = app.getPath('home');
    const broadPaths = selected.filePaths.filter((path) => path === home || path === parse(path).root);
    if (broadPaths.length > 0) {
      const warning = await dialog.showMessageBox(mainWindow, {
        type: 'warning',
        title: 'Grant broad file access?',
        message: 'This folder contains a very large part of your Mac.',
        detail: `${broadPaths.join('\n')}\n\nModels will be able to request reads anywhere inside it. Sensitive-looking files still receive a separate native prompt.`,
        buttons: ['Cancel', 'Grant broad access'],
        defaultId: 0,
        cancelId: 0,
        noLink: true,
      });
      if (warning.response !== 1) return workspaces.list();
    }
    return workspaces.add(selected.filePaths);
  });
  ipcMain.handle('router-desk:remove-workspace', async (event, workspaceId: unknown) => {
    assertTrustedSender(event);
    if (typeof workspaceId !== 'string') throw new Error('Invalid workspace identifier.');
    return workspaces.remove(workspaceId);
  });
  ipcMain.handle('router-desk:execute-tool', (event, request: unknown) => {
    assertTrustedSender(event);
    if (!isNativeToolRequest(request)) throw new Error('Invalid local tool request.');
    return executor.execute(request);
  });
  ipcMain.handle('router-desk:open-full-disk-access', async (event) => {
    assertTrustedSender(event);
    await shell.openExternal('x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles');
  });
}

function configureSessionSecurity() {
  session.defaultSession.setPermissionRequestHandler((_webContents, _permission, callback) => callback(false));
  session.defaultSession.setPermissionCheckHandler(() => false);
}

function assertTrustedSender(event: IpcMainInvokeEvent) {
  if (
    !mainWindow ||
    event.sender !== mainWindow.webContents ||
    event.senderFrame !== mainWindow.webContents.mainFrame ||
    new URL(event.senderFrame.url).origin !== new URL(localOrigin).origin
  ) {
    throw new Error('Untrusted desktop request.');
  }
}

function isNativeToolRequest(value: unknown): value is NativeToolRequest {
  if (!value || typeof value !== 'object') return false;
  const request = value as Partial<NativeToolRequest>;
  return (
    typeof request.toolCallId === 'string' &&
    typeof request.toolName === 'string' &&
    isNativeToolName(request.toolName) &&
    'input' in request
  );
}

function queueNativeApproval(request: ApprovalRequest) {
  const result = approvalQueue.then(async () => {
    if (!mainWindow) return false;
    const answer = await dialog.showMessageBox(mainWindow, {
      type: request.destructive ? 'warning' : 'question',
      title: request.title,
      message: request.message,
      detail: request.detail,
      buttons: ['Cancel', request.actionLabel],
      defaultId: 0,
      cancelId: 0,
      noLink: true,
    });
    return answer.response === 1;
  });
  approvalQueue = result.then(() => undefined, () => undefined);
  return result;
}

function isAllowedExternalUrl(value: string) {
  try {
    return new URL(value).protocol === 'https:';
  } catch {
    return false;
  }
}
