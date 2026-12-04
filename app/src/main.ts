// Minutes' Electron main process: records and transcribes live with minutes-asr, then runs the
// Python pipeline (speakers, decisions, actions) on the recording, and shows the result.
//
//   electron .                                   the app
//   electron . --show m.minutes.json --screenshot out.png   render saved minutes to an image and quit
import { app, BrowserWindow, dialog, ipcMain } from 'electron'
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

const ROOT = resolve(__dirname, '..', '..')
const win32 = process.platform === 'win32'
const paths = {
  asr: process.env.MINUTES_ASR ?? [join(ROOT, 'asr', 'build', 'Release', 'minutes-asr.exe'), join(ROOT, 'asr', 'build', 'minutes-asr')].find(existsSync) ?? '',
  model: process.env.MINUTES_MODEL ?? join(ROOT, 'third_party', 'models', 'ggml-large-v3-turbo.bin'),
  python: process.env.MINUTES_PYTHON ?? join(ROOT, 'pipeline', '.venv', win32 ? 'Scripts/python.exe' : 'bin/python'),
  pipeline: join(ROOT, 'pipeline'),
}

let win: BrowserWindow
let live: ChildProcessWithoutNullStreams | null = null
let session: { wav: string; asr: string } | null = null

function lines(stream: NodeJS.ReadableStream, each: (line: string) => void) {
  let buf = ''
  stream.on('data', (chunk: Buffer) => {
    buf += chunk.toString()
    let nl: number
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim()
      buf = buf.slice(nl + 1)
      if (line) each(line)
    }
  })
}

function process_(wav: string, asr: string | null) {
  const out = wav.replace(/\.wav$/i, '') + '.minutes.json'
  const args = ['-m', 'minutes.process', wav, '--out', out, ...(asr ? ['--asr', asr] : [])]
  const p = spawn(paths.python, args, { cwd: paths.pipeline })
  lines(p.stderr, (line) => {
    try {
      const msg = JSON.parse(line)
      if (msg.stage) win.webContents.send('stage', msg.stage)
    } catch {
      /* library chatter */
    }
  })
  let failed = false
  // A missing Python would otherwise be an uncaught 'error' event that closes the app.
  p.on('error', (err) => {
    failed = true
    win.webContents.send('error', `processing could not start (${err.message}); is the Python environment set up?`)
  })
  p.on('close', (code) => {
    if (failed) return
    if (code === 0 && existsSync(out)) win.webContents.send('minutes', JSON.parse(readFileSync(out, 'utf-8')))
    else win.webContents.send('error', `processing failed (exit ${code}); is the Python environment set up?`)
  })
}

ipcMain.handle('start', () => {
  if (live) return
  if (!existsSync(paths.asr)) return `minutes-asr not found; build it (see README)`
  const dir = join(app.getPath('documents'), 'Minutes')
  mkdirSync(dir, { recursive: true })
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)
  session = { wav: join(dir, `meeting-${stamp}.wav`), asr: join(dir, `meeting-${stamp}.jsonl`) }
  const transcript: string[] = []
  live = spawn(paths.asr, ['live', '--model', paths.model, '--record', session.wav])
  lines(live.stdout, (line) => {
    transcript.push(line)
    try {
      win.webContents.send('segment', JSON.parse(line))
    } catch {
      /* not a segment */
    }
  })
  live.on('error', (err) => {
    live = null
    session = null
    win.webContents.send('error', `minutes-asr could not start: ${err.message}`)
  })
  lines(live.stderr, (line) => win.webContents.send('status', line))
  live.on('close', () => {
    live = null
    if (!session) return
    writeFileSync(session.asr, transcript.join('\n') + '\n')
    process_(session.wav, session.asr)
  })
  return null
})

ipcMain.handle('stop', () => {
  live?.stdin.write('stop\n')
})

ipcMain.handle('open', async () => {
  const r = await dialog.showOpenDialog(win, { filters: [{ name: 'Recordings', extensions: ['wav'] }, { name: 'Minutes', extensions: ['json'] }] })
  if (r.canceled || !r.filePaths[0]) return
  const file = r.filePaths[0]
  if (file.endsWith('.json')) win.webContents.send('minutes', JSON.parse(readFileSync(file, 'utf-8')))
  else process_(file, null)
})

ipcMain.handle('export', async (_e, markdown: string) => {
  const r = await dialog.showSaveDialog(win, { defaultPath: 'minutes.md', filters: [{ name: 'Markdown', extensions: ['md'] }] })
  if (!r.canceled && r.filePath) writeFileSync(r.filePath, markdown)
})

app.whenReady().then(async () => {
  const showAt = process.argv.indexOf('--show')
  const shotAt = process.argv.indexOf('--screenshot')
  win = new BrowserWindow({
    width: 1280,
    height: 860,
    show: shotAt < 0,
    title: 'Minutes',
    webPreferences: { preload: join(__dirname, 'preload.js'), contextIsolation: true, sandbox: true },
  })
  await win.loadFile(join(ROOT, 'app', 'renderer', 'index.html'))
  if (showAt > 0) win.webContents.send('minutes', JSON.parse(readFileSync(process.argv[showAt + 1], 'utf-8')))
  if (shotAt > 0) {
    await new Promise((r) => setTimeout(r, 1500))
    writeFileSync(process.argv[shotAt + 1], (await win.webContents.capturePage()).toPNG())
    app.quit()
  }
})
app.on('window-all-closed', () => {
  live?.stdin.write('stop\n')
  app.quit()
})
