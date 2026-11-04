// The meeting data the pipeline writes (pipeline/minutes/process.py) and what the app does with it.

export interface Line {
  speaker: string
  start: number
  end: number
  text: string
}

export interface Item {
  type: 'decision' | 'action'
  text: string
  quote: string
  speaker: string
  start: number
  end: number
}

export interface Minutes {
  recording: string
  duration: number
  speakers: string[]
  lines: Line[]
  items: Item[]
  extraction: { parts?: number; proposed?: number; dropped_unanchored?: number; kept?: number }
}

/** 75.4 -> "1:15", 3725 -> "1:02:05". */
export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds))
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const sec = String(s % 60).padStart(2, '0')
  return h ? `${h}:${String(m).padStart(2, '0')}:${sec}` : `${m}:${sec}`
}

/** The name shown for a speaker: the one the user gave, or "Speaker 1", "Speaker 2"... in order of first words. */
export function speakerNames(lines: Line[], given: Record<string, string> = {}): Record<string, string> {
  const order: string[] = []
  for (const l of lines) if (!order.includes(l.speaker)) order.push(l.speaker)
  return Object.fromEntries(order.map((s, i) => [s, given[s]?.trim() || `Speaker ${i + 1}`]))
}

/** How long each speaker talked, longest first. */
export function talkTime(lines: Line[]): [string, number][] {
  const t: Record<string, number> = {}
  for (const l of lines) t[l.speaker] = (t[l.speaker] ?? 0) + (l.end - l.start)
  return Object.entries(t).sort((a, b) => b[1] - a[1])
}

/** The minutes as Markdown: decisions, actions (with who and when), then the transcript. */
export function markdown(m: Minutes, names: Record<string, string>, title = 'Meeting minutes'): string {
  const out = [`# ${title}`, '', `Recording: ${m.recording} (${clock(m.duration)})`, '']
  for (const [kind, heading] of [['decision', 'Decisions'], ['action', 'Action items']] as const) {
    const items = m.items.filter((i) => i.type === kind)
    out.push(`## ${heading}`, '')
    if (!items.length) out.push('None found.', '')
    for (const i of items) {
      const box = kind === 'action' ? '- [ ] ' : '- '
      out.push(`${box}${i.text}`, `  > "${i.quote}" (${names[i.speaker] ?? i.speaker}, ${clock(i.start)})`)
    }
    out.push('')
  }
  out.push('## Transcript', '')
  for (const l of m.lines) out.push(`**${names[l.speaker] ?? l.speaker}** [${clock(l.start)}]: ${l.text}`, '')
  return out.join('\n')
}

/** The line being spoken at a time in the recording (for highlighting during playback). */
export function lineAt(lines: Line[], t: number): number {
  let lo = 0
  let hi = lines.length - 1
  let found = -1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    if (lines[mid].start <= t) {
      found = mid
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }
  return found >= 0 && t <= lines[found].end + 1 ? found : -1
}
