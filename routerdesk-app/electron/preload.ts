import { contextBridge, ipcRenderer } from 'electron';
import type { RouterDeskNativeApi } from '../src/native-api';

const api: RouterDeskNativeApi = {
  isNative: true,
  getAppInfo: () => ipcRenderer.invoke('router-desk:get-app-info'),
  getWorkspaces: () => ipcRenderer.invoke('router-desk:get-workspaces'),
  chooseWorkspace: () => ipcRenderer.invoke('router-desk:choose-workspace'),
  removeWorkspace: (workspaceId) => ipcRenderer.invoke('router-desk:remove-workspace', workspaceId),
  executeTool: (request) => ipcRenderer.invoke('router-desk:execute-tool', request),
  openFullDiskAccessSettings: () => ipcRenderer.invoke('router-desk:open-full-disk-access'),
};

contextBridge.exposeInMainWorld('routerDesk', Object.freeze(api));
