import { describe, expect, it } from 'vitest'
import { clock, lineAt, markdown, speakerNames, talkTime, type Minutes } from '../renderer/src/minutes'

const m: Minutes = {
  recording: 'meeting.wav',
  duration: 3725,
  speakers: ['S1', 'S0'],
  lines: [
    { speaker: 'S1', start: 0, end: 4, text: 'Let us start.' },
    { speaker: 'S0', start: 5, end: 9, text: 'I will send the budget by Friday.' },
    { speaker: 'S1', start: 10, end: 20, text: 'Then we go with the rubber case.' },
  ],
  items: [
    { type: 'action', text: 'S0 sends the budget by Friday.', quote: 'I will send the budget by Friday', speaker: 'S0', start: 5, end: 9 },
    { type: 'decision', text: 'The case will be rubber.', quote: 'we go with the rubber case', speaker: 'S1', start: 10, end: 20 },
  ],
  extraction: {},
}

describe('minutes', () => {
  it('formats times', () => {
    expect(clock(75.4)).toBe('1:15')
    expect(clock(3725)).toBe('1:02:05')
  })
  it('names speakers in order of appearance, keeping names the user gave', () => {
    expect(speakerNames(m.lines)).toEqual({ S1: 'Speaker 1', S0: 'Speaker 2' })
    expect(speakerNames(m.lines, { S0: 'Ana ' })).toEqual({ S1: 'Speaker 1', S0: 'Ana' })
  })
  it('totals talk time', () => {
    expect(talkTime(m.lines)).toEqual([['S1', 14], ['S0', 4]])
  })
  it('writes Markdown minutes with quotes, speakers and times', () => {
    const md = markdown(m, { S0: 'Ana', S1: 'Dan' })
    expect(md).toContain('## Decisions\n\n- The case will be rubber.\n  > "we go with the rubber case" (Dan, 0:10)')
    expect(md).toContain('- [ ] S0 sends the budget by Friday.')
    expect(md).toContain('**Ana** [0:05]: I will send the budget by Friday.')
  })
  it('finds the line at a playback time', () => {
    expect(lineAt(m.lines, 6)).toBe(1)
    expect(lineAt(m.lines, 4.5)).toBe(0) // within a second after a line ends
    expect(lineAt(m.lines, 30)).toBe(-1)
  })
})
