import { clock, lineAt, markdown, speakerNames, talkTime, type Item, type Minutes } from './minutes.js'

interface Bridge {
  start(): Promise<string | null>
  stop(): Promise<void>
  open(): Promise<void>
  exportMarkdown(md: string): Promise<void>
  onSegment(cb: (s: { start: number; end: number; text: string }) => void): void
  onStatus(cb: (s: string) => void): void
  onStage(cb: (s: string) => void): void
  onMinutes(cb: (m: Minutes) => void): void
  onError(cb: (s: string) => void): void
}
const api = (window as unknown as { minutes: Bridge }).minutes
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T

const recordBtn = $<HTMLButtonElement>('record')
const exportBtn = $<HTMLButtonElement>('export')
const status = $('status')
const transcript = $('transcript')
const player = $<HTMLAudioElement>('player')
let recording = false
let current: Minutes | null = null
const given: Record<string, string> = {}

function el(tag: string, cls = '', text = ''): HTMLElement {
  const e = document.createElement(tag)
  if (cls) e.className = cls
  if (text) e.textContent = text
  return e
}

function play(t: number) {
  if (!player.src) return
  player.currentTime = Math.max(0, t - 0.5)
  void player.play()
}

recordBtn.addEventListener('click', async () => {
  if (!recording) {
    const err = await api.start()
    if (err) {
      status.textContent = err
      return
    }
    recording = true
    current = null
    transcript.replaceChildren()
    recordBtn.textContent = '■ Stop'
    status.textContent = 'Listening… each sentence appears when the speaker pauses.'
  } else {
    await api.stop()
    recording = false
    recordBtn.textContent = '● Record a meeting'
    status.textContent = 'Stopped; working out who said what…'
  }
})
$('open').addEventListener('click', () => api.open())
exportBtn.addEventListener('click', () => current && api.exportMarkdown(markdown(current, speakerNames(current.lines, given))))

api.onSegment((s) => {
  const li = el('li')
  li.append(el('span', 'time', clock(s.start)), el('span', 'text', s.text))
  transcript.append(li)
  li.scrollIntoView({ block: 'end' })
})
api.onStatus((s) => {
  if (s.startsWith('listening')) status.textContent = `Listening on ${s.slice(13)}…`
})
api.onStage((s) => (status.textContent = s === 'done' ? '' : `${s[0].toUpperCase()}${s.slice(1)}…`))
api.onError((s) => (status.textContent = s))
api.onMinutes((m) => {
  current = m
  exportBtn.disabled = false
  status.textContent = ''
  render()
})

function render() {
  if (!current) return
  const m = current
  const names = speakerNames(m.lines, given)
  const slot = Object.fromEntries(Object.keys(names).map((s, i) => [s, (i % 6) + 1]))
  player.src = 'file:///' + m.recording.replace(/\\/g, '/')
  player.hidden = false

  // Speakers: talk time and a field to name them.
  const sp = $('speakers')
  sp.replaceChildren(
    ...talkTime(m.lines).map(([s, secs]) => {
      const box = el('label', `speaker s${slot[s]}`)
      const input = document.createElement('input')
      input.value = names[s]
      input.addEventListener('change', () => {
        given[s] = input.value
        render()
      })
      box.append(el('i', 'swatch'), input, el('span', 'muted', clock(secs)))
      return box
    }),
  )

  transcript.replaceChildren(
    ...m.lines.map((l) => {
      const li = el('li', `s${slot[l.speaker]}`)
      li.append(el('button', 'time', clock(l.start)), el('strong', '', names[l.speaker]), el('span', 'text', l.text))
      li.querySelector('button')!.addEventListener('click', () => play(l.start))
      return li
    }),
  )

  const list = (id: string, items: Item[]) => {
    const ul = $(id)
    ul.replaceChildren(
      ...(items.length
        ? items.map((i) => {
            const li = el('li')
            const quote = el('button', 'quote', `“${i.quote}”`)
            quote.title = 'Play this moment'
            quote.addEventListener('click', () => play(i.start))
            li.append(el('div', '', i.text), quote, el('div', 'muted small', `${names[i.speaker] ?? i.speaker}, ${clock(i.start)}`))
            return li
          })
        : [el('li', 'muted', 'None found.')]),
    )
  }
  list('decisions', m.items.filter((i) => i.type === 'decision'))
  list('actions', m.items.filter((i) => i.type === 'action'))
  const x = m.extraction
  $('extraction').textContent = x.proposed
    ? `Every item quotes the transcript. ${x.dropped_unanchored} of ${x.proposed} proposed by the model were dropped because their quote is not in the transcript.`
    : ''
}

// Follow playback in the transcript.
player.addEventListener('timeupdate', () => {
  if (!current) return
  const i = lineAt(current.lines, player.currentTime)
  transcript.querySelectorAll('li.playing').forEach((li) => li.classList.remove('playing'))
  if (i >= 0) transcript.children[i]?.classList.add('playing')
})
