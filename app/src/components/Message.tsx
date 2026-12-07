import { AlertTriangle } from 'lucide-react'

/** Feedback for a failure: what happened, what to do next, how to get help.
 *  The raw text from the engine stays available under "Technical details" (nothing is hidden, nothing is the headline). */
const ISSUES = 'https://github.com/jayaprakash-pixel/rope/issues'

type Advice = { title: string; steps: string[] }

function explain(raw: string, where: string): Advice {
  const t = raw.toLowerCase()
  if (/failed to fetch|networkerror|load failed|econnrefused|502|503|504/.test(t))
    return { title: 'Rope could not reach its background service', steps: ['Close this tab and start Rope again from the Start menu.', 'If it still fails, restart the laptop and try once more.'] }
  if (/out of memory|memory|ram|alloc|oom/.test(t))
    return { title: 'This laptop ran out of memory', steps: ['Close big programs, such as the browser tabs you do not need and games.', 'Pick a smaller picture size or the Fast quality, then try again.'] }
  if (/disk|no space|enospc|no room/.test(t))
    return { title: 'The disk is full', steps: ['Free at least 6 GB on the drive that holds Rope, then try again.', 'You can delete old pictures in the Gallery folder.'] }
  if (/not found|no such file|missing|cannot open|can't open/.test(t))
    return { title: 'Rope could not find a file it needs', steps: ['Check that the model is downloaded (the model list says "not downloaded" if it is not).', 'For your own model file, check the path and that the drive is still connected.'] }
  if (/cancel/.test(t)) return { title: 'The picture was cancelled', steps: ['Nothing is broken. Press Generate to start again.'] }
  return { title: `Rope could not ${where}`, steps: ['Try again. Most problems go away on a second try.', 'If it happens again, send us the technical details below.'] }
}

export default function Message({ raw, where = 'finish this step' }: { raw: string; where?: string }) {
  const h = explain(raw, where)
  return (
    <div className="msg" role="alert">
      <div className="row"><AlertTriangle size={20} aria-hidden /><h3>{h.title}</h3></div>
      <p>What to do:</p>
      <ul>{h.steps.map((s) => <li key={s}>{s}</li>)}</ul>
      <div className="row">
        <a href={ISSUES} target="_blank" rel="noreferrer">Ask for help (opens GitHub)</a>
      </div>
      <details><summary>Technical details</summary><code>{raw}</code></details>
    </div>
  )
}

/** A small "?" that explains a technical word in plain language (hover, focus or long-press). */
export const Help = ({ text }: { text: string }) => (
  <span className="help" tabIndex={0} role="img" aria-label={text} title={text}>?</span>
)
