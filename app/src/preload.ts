// The only bridge between the page and the main process.
import { contextBridge, ipcRenderer } from 'electron'

const on = (channel: string) => (cb: (value: any) => void) => {
  ipcRenderer.on(channel, (_e, value) => cb(value))
}

contextBridge.exposeInMainWorld('minutes', {
  start: (): Promise<string | null> => ipcRenderer.invoke('start'),
  stop: (): Promise<void> => ipcRenderer.invoke('stop'),
  open: (): Promise<void> => ipcRenderer.invoke('open'),
  exportMarkdown: (md: string): Promise<void> => ipcRenderer.invoke('export', md),
  onSegment: on('segment'),
  onStatus: on('status'),
  onStage: on('stage'),
  onMinutes: on('minutes'),
  onError: on('error'),
})
