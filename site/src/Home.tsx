import { useEffect, useMemo, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { Check, CircleDashed, Clock, Download, MonitorDown, Play, ShieldCheck } from 'lucide-react'
import Nav, { Footer } from './components/Nav'
import plans from './data/plans.json'
import { SHOWCASE } from './data/showcase'
import { DOWNLOAD, SETUP_MB, SETUP_SHA256, VERSION, reducedMotion } from './site'

const fmt = (s: number) => (s < 60 ? `${s} s` : s < 3600 ? `${Math.floor(s / 60)} min${s % 60 ? ` ${s % 60} s` : ''}` : `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`)
const model = (m: string) => m.split(' · ')[0]
const short = (m: string) => model(m).replace('FLUX.1-schnell Q4_K', 'FLUX schnell')
const pic = (file: string) => `/showcase/${file}`

/* ------------------------------------------------------------------ one instant print */
function Print({ i, developing, style, onClick, label }: { i: number; developing?: boolean; style?: React.CSSProperties; onClick?: () => void; label?: string }) {
  const s = SHOWCASE[i]
  const [done, setDone] = useState(!developing)
  const [live, setLive] = useState(false)   // the caption says "developing…" while the haze clears
  useEffect(() => {
    if (!developing) { setDone(true); setLive(false); return }
    const still = reducedMotion()
    setDone(false); setLive(!still)
    const t = setTimeout(() => setDone(true), still ? 0 : 350)
    const u = setTimeout(() => setLive(false), still ? 0 : 3400)
    return () => { clearTimeout(t); clearTimeout(u) }
  }, [developing])
  const body = (
    <>
      <span className="print-photo"><img src={pic(s.file)} alt={s.prompt} width={512} height={512} className={done ? 'developed' : ''} /></span>
      <span className={live ? 'print-caption live' : 'print-caption'}>{live ? `developing… ${s.secs} s` : `${short(s.model)} · ${s.secs} s`}</span>
    </>
  )
  return onClick
    ? <button type="button" className="print" style={style} onClick={onClick} aria-label={label ?? `Show the picture: ${s.prompt}`}>{body}</button>
    : <figure className="print" style={style}>{body}</figure>
}

/* ------------------------------------------------------------------ hero: a stack of prints on the table */
const STACK = [0, 4, 1, 5]                       // lighthouse, robot, fox, mountains
const SPOTS: React.CSSProperties[] = [
  // back row sits high and the front row low, so every caption stays readable
  { left: '0%', top: '2%', rotate: '-6deg' },
  { left: '50%', top: '0%', rotate: '5deg' },
  { left: '6%', top: '50%', rotate: '3deg' },
  { left: '52%', top: '48%', rotate: '-4deg' },
]

function Hero() {
  // the order of the stack; the last one is on top and is the one that develops
  const [order, setOrder] = useState(STACK)
  const top = order[order.length - 1]
  return (
    <section className="hero" aria-labelledby="hero-title">
      <div className="wrap hero-grid">
        <div className="hero-copy">
          <h1 id="hero-title">Pictures that develop on the laptop you own.</h1>
          <p className="lede">Rope reads your laptop, tells you how long each picture will take, then makes it right here. No cloud, no account, no big graphics card.</p>
          <div className="actions">
            <a className="btn btn-primary" href={DOWNLOAD}><MonitorDown size={19} aria-hidden /> Download for Windows <small>{SETUP_MB} MB</small></a>
            <a className="link" href="#film"><Play size={16} aria-hidden /> Watch the 1-minute film</a>
          </div>
          <p className="facts">Free · Windows 10 and 11 · works offline after one model download</p>
        </div>
        <div className="stack" role="group" aria-label="Pictures made by Rope on a 2021 laptop. Select one to bring it to the top.">
          {order.map((i, pos) => (
            <Print key={i} i={i} developing={i === top} onClick={() => setOrder((o) => [...o.filter((x) => x !== i), i])}
              style={{ ...SPOTS[STACK.indexOf(i)], zIndex: pos + 1 }} />
          ))}
          <p className="stack-note">Made on a 2021 laptop: Ryzen 5, 8 GB, GTX 1650. Times are real.</p>
        </div>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ the film, in a large print */
function Film() {
  return (
    <section id="film" className="band">
      <div className="wrap">
        <h2>Watch one real run.</h2>
        <p className="sub">The plan before the run, a picture forming step by step, the plan for other laptops, and a big model file of your own. Nothing is sped up.</p>
        <div className="film-row">
        <figure className="print print-wide">
          <span className="print-photo">
            <video controls playsInline preload="metadata" poster="/demo-poster.webp" width={1920} height={1080} aria-label="Rope film, 1 minute, with narration and captions">
              <source src="/demo.mp4" type="video/mp4" />
              <track kind="captions" src="/demo.vtt" srcLang="en" label="English" />
            </video>
          </span>
          <figcaption className="print-caption">Rope, recorded on the laptop it was built on · 1 min</figcaption>
        </figure>
        {/* the short version, vertical, as a second print beside the film */}
        <figure className="print print-tall">
          <span className="print-photo">
            <video controls playsInline preload="none" poster="/rope-ad-poster.webp" width={720} height={1280} aria-label="Rope, the short version, 1 minute 45 seconds, with narration and captions in the picture">
              <source src="/rope-ad.mp4" type="video/mp4" />
            </video>
          </span>
          <figcaption className="print-caption">The short version · 1 min 45 s</figcaption>
        </figure>
        </div>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ how it works: the lab slip */
const STEPS = [
  { t: 'It reads the laptop.', d: 'Processor, the memory that is really free, the graphics card, the disk speed, and whether you are on battery. Nothing leaves the laptop.' },
  { t: 'It plans the picture.', d: 'For every model: does it fit, at which size, how many steps, and how many seconds. What cannot fit is refused, with the reason.' },
  { t: 'It makes the picture here.', d: 'You watch it sharpen step by step. Pause it, or change the prompt halfway; the change is taken at the next step.' },
  { t: 'It keeps it for you.', d: 'The picture goes to your gallery on this laptop, with its prompt, seed and real time.' },
]

function How() {
  return (
    <section id="how">
      <div className="wrap how">
        <div>
          <h2>It tells you the wait before it starts.</h2>
          <ol className="steps">{STEPS.map((s) => <li key={s.t}><b>{s.t}</b> {s.d}</li>)}</ol>
        </div>
        <figure className="slip" aria-label="Example of what Rope reads and plans on the laptop it was built on">
          <p className="slip-head">ROPE · THIS LAPTOP</p>
          <dl>
            <dt>Processor</dt><dd>Ryzen 5 5600H · 6 cores · AVX2</dd>
            <dt>Memory</dt><dd>8 GB · 2.1 GB free</dd>
            <dt>Graphics</dt><dd>GTX 1650 · 4 GB</dd>
            <dt>Disk</dt><dd>NVMe · 3.3 GB/s</dd>
          </dl>
          <p className="slip-rule" aria-hidden />
          <dl>
            <dt>Model</dt><dd>SDXL-Turbo</dd>
            <dt>Picture</dt><dd>512 × 512 · 1 step</dd>
            <dt>Memory</dt><dd>1.4 GB · fits</dd>
            <dt className="slip-big">Ready in</dt><dd className="slip-big">~16 s</dd>
          </dl>
          <p className="slip-rule" aria-hidden />
          <p className="slip-foot">Real time: 16 s. Saved to the gallery.</p>
        </figure>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ will it run on my laptop: the planner slip */
type Plan = { key: string; label: string; sub: string; ram: number; gpu: string | null; models: { id: string; title: string; runs: boolean; tested: boolean; s?: number; size?: number; steps?: number; gpu?: boolean; dl?: number; why?: string }[] }

function Planner() {
  const all = plans as Plan[]
  const [key, setKey] = useState('8gb')
  const p = all.find((x) => x.key === key)!
  const rows = useMemo(() => [...p.models].filter((m) => m.runs).sort((a, b) => (a.s ?? 0) - (b.s ?? 0)), [p])
  return (
    <section id="planner" className="band">
      <div className="wrap">
        <h2>Will it run on your laptop?</h2>
        <p className="sub">Real answers from Rope's planner for four kinds of laptop: every model, and the time for one picture. On your laptop, Rope makes this list for you.</p>
        <div className="planner">
          <div className="profiles" role="tablist" aria-label="Kinds of laptop">
            {all.map((x) => (
              <button key={x.key} role="tab" aria-selected={x.key === key} className="profile" onClick={() => setKey(x.key)}>
                <b>{x.label}</b><span>{x.sub}</span>
              </button>
            ))}
          </div>
          <div className="slip slip-list" role="tabpanel" aria-label={`Plan for: ${p.label}`}>
            <p className="slip-head">PLAN · {p.label.toUpperCase()}</p>
            <ol className="plan-rows">
              <AnimatePresence initial={false}>
                {rows.map((m) => (
                  <motion.li layout="position" key={m.id} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.25 }}>
                    <span className="pr-name">{m.title.replace(/ \(.*\)$/, '')}
                      {m.gpu && <em className="tag">graphics card</em>}{!m.tested && <em className="tag tag-quiet">not tested yet</em>}</span>
                    <span className="pr-meta">{m.size} px · {m.steps} step{m.steps === 1 ? '' : 's'}{m.dl ? ` · ${m.dl} GB download` : ''}</span>
                    <span className="pr-time">~{fmt(m.s ?? 0)}</span>
                  </motion.li>
                ))}
              </AnimatePresence>
            </ol>
          </div>
        </div>
        <p className="note">Times for one picture at "balanced" quality, with the model already downloaded. All 17 models have made a correct picture on Rope. 13 of them were run on a second laptop (Linux, processor only); the three 25-step SDXL models ran there at 768 px.</p>
        <Versus />
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ without Rope vs with Rope: measured on the same laptop */
// "without" = stable-diffusion.cpp (master-1090, Nov 2026), default settings, bench/diffusion/RESULTS.md (Phase 0).
// "with" = Rope, bench/rope/RESULTS.md and the 0.1.2 runs. Same laptop: Ryzen 5 5600H, 8 GB, GTX 1650 4 GB.
// without: null = it did not run.
const VERSUS: { t: string; d: string; without: number | null; why?: string; with: number }[] = [
  // was: { t: 'SD-Turbo · 4 GB laptop, no graphics card', ... }  ("4 GB laptop" was a memory cap on the 8 GB laptop, not a real 4 GB laptop)
  { t: 'SD-Turbo · 4 GB RAM (simulated), no graphics card', d: '512 px · full-quality decoder', without: 80.7, with: 18.0 },
  { t: 'SD-Turbo · 8 GB laptop, no graphics card', d: '512 px · full-quality decoder', without: 70.9, with: 19.4 },
  // was: { t: 'SD-Turbo · 8 GB + GTX 1650', ... }
  { t: 'SD-Turbo · 8 GB RAM + GTX 1650 (4 GB VRAM)', d: '512 px · full-quality decoder', without: 21.4, with: 8.7 },
  // was: { t: 'FLUX.1-schnell · 8 GB + GTX 1650', ... }
  { t: 'FLUX.1-schnell · 8 GB RAM + GTX 1650 (4 GB VRAM)', d: '512 px · 4 steps', without: 120.7, with: 110.7 },
  // was: { t: 'FLUX.1-schnell · 4 GB laptop, no graphics card', ... }
  { t: 'FLUX.1-schnell · 4 GB RAM (simulated), no graphics card', d: '512 px · 4 steps', without: null, why: 'did not run: out of memory', with: 308.9 },
]

function Versus() {
  return (
    <div id="versus" className="versus-block">
        <h2>Without Rope, the same picture takes longer, or does not run.</h2>
        <p className="sub">The same laptop, the same models, the same picture. "Without Rope" is stable-diffusion.cpp, a popular free program that runs these models on your own computer, with its default settings. All times were measured on one 8 GB laptop, not estimated. The rows marked "4 GB RAM (simulated)" run on that laptop with its memory capped to act like a 4 GB laptop and the graphics card off. They are not a real 4 GB laptop. "VRAM" is the memory of the graphics card.</p>
        {/* was: ...Both are measured, not estimated.</p>   (the 4 GB rows are simulated; said so above) */}
        <div className="slip slip-list versus">
          <p className="slip-head">ONE PICTURE · TIME FROM START TO FINISH</p>
          <ol className="vs-rows">
            {VERSUS.map((v) => {
              const max = Math.max(v.without ?? 0, v.with)
              return (
                <li key={v.t}>
                  <span className="pr-name">{v.t}</span>
                  <span className="pr-meta">{v.d}</span>
                  <span className="vs-bar vs-without"><i style={{ width: v.without ? `${(v.without / max) * 100}%` : '0%' }} /><b>Without Rope</b><em>{v.without ? fmt(Math.round(v.without)) : v.why}</em></span>
                  <span className="vs-bar vs-with"><i style={{ width: `${(v.with / max) * 100}%` }} /><b>With Rope</b><em>{fmt(Math.round(v.with))}{v.without ? ` · ${(v.without / v.with).toFixed(1)}× faster` : ' · it runs'}</em></span>
                </li>
              )
            })}
          </ol>
        </div>
        <p className="note">The "4 GB RAM (simulated)" FLUX time (5 min 9 s) was one run on a fast processor (Ryzen 5) with a warm disk cache. A real 4 GB laptop with a slower processor and disk will take longer: the table above plans about 22 minutes for an old Core i3 with 4 GB of RAM. With a 4 GB graphics card and 8 GB or more of RAM, expect about 2 minutes.</p>
        <p className="note">Rope is faster mainly because it plans each picture for the laptop: it keeps the model file on disk and reads only the part it needs, instead of copying the whole model into memory, and it chooses a decoder that fits. The pictures are the same: Rope's output matches the reference implementation (diffusers) to within 88 dB PSNR. Measurements: bench/diffusion/RESULTS.md and bench/rope/RESULTS.md in the source code.</p>
    </div>
  )
}

/* ------------------------------------------------------------------ the prints, all six */
function Prints() {
  return (
    <section id="pictures">
      <div className="wrap">
        <h2>Six pictures, one ordinary laptop.</h2>
        <p className="sub">Each caption is the model and the real time it took on a 2021 laptop with 8 GB of memory and a 4 GB graphics card.</p>
        <div className="table-prints">
          {SHOWCASE.map((s, i) => (
            <figure className="print" key={s.file} style={{ rotate: `${[-2, 1.5, -1, 2, -1.5, 1][i]}deg` }}>
              <span className="print-photo"><img src={pic(s.file)} alt={s.prompt} width={512} height={512} loading="lazy" className="developed" /></span>
              <figcaption className="print-caption">{model(s.model)} · {s.secs} s</figcaption>
              <p className="print-prompt">“{s.prompt}”</p>
            </figure>
          ))}
        </div>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ what it does: a plain list */
const DOES = [
  ['Runs on the processor alone', 'AVX2 and SSE4.1 kernels for any 64-bit laptop. An NVIDIA card is used when there is one.'],
  ['Live preview and steering', 'Watch each step, pause, or change the prompt halfway.'],
  ['Your own model files', 'Paste the path of a model you already have, even a big one. Rope checks it and finds a way to run it.'],
  ['LoRA styles and ×4 upscale', 'Add a style with a strength slider; turn a 512 picture into 2048.'],
  ['Private by design', 'Offline after the model download. No account, no tracking. Model files are checked before first use.'],
  ['For developers', 'A local HTTP API and a C library, with examples. Open source, MIT licence.'],
]

function Does() {
  return (
    <section id="features" className="band">
      <div className="wrap does">
        <h2>Small laptop, the whole studio.</h2>
        <dl>{DOES.map(([t, d]) => <div key={t}><dt>{t}</dt><dd>{d}</dd></div>)}</dl>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ honest status: three taped notes */
const NOTES = [
  { h: 'Built and tested', icon: <Check size={16} aria-hidden />, cls: 'note-ok', items: ['SD 1.5, SD 2.x, SD-Turbo, SDXL, SDXL-Turbo, FLUX.1-schnell', 'Processor (AVX2, SSE4.1) and NVIDIA graphics cards', 'The plan: model, size, steps, memory and time', 'Live preview, pause, prompt change', 'LoRA, ×4 upscale, your own model files', 'Windows installer, local API, C library'] },
  { h: 'Works, with limits', icon: <CircleDashed size={16} aria-hidden />, cls: 'note-warn', items: ['13 of 17 models were run on one Linux laptop (processor only), not yet in the Windows app', 'GPU time estimates are 30–60% off on RTX laptops', 'Linux: command line only, built from source', 'Not code-signed yet: Windows warns first', 'Models download from the installer, not from the app'] },
  { h: 'Not yet', icon: <Clock size={16} aria-hidden />, cls: 'note-next', items: ['Video models', 'Text models', 'macOS', 'A code-signed installer', 'A download button in the app'] },
]

function Status() {
  return (
    <section id="status">
      <div className="wrap">
        <h2>What works today, honestly.</h2>
        <p className="sub">Version {VERSION}. Every line under "built and tested" has a check that ran.</p>
        <div className="notes">
          {NOTES.map((n, i) => (
            <div className={`taped ${n.cls}`} key={n.h} style={{ rotate: `${[-1.2, 0.8, -0.6][i]}deg` }}>
              <h3>{n.icon}{n.h}</h3>
              <ul>{n.items.map((t) => <li key={t}>{t}</li>)}</ul>
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ how it is built */
function Built() {
  const box = (x: number, y: number, w: number, t: string, s: string, strong = false) => (
    <g transform={`translate(${x} ${y})`}>
      <rect width={w} height="70" rx="6" className={strong ? 'd-box d-strong' : 'd-box'} />
      <text x="16" y="30" className="d-title">{t}</text>
      <text x="16" y="52" className="d-sub">{s}</text>
    </g>
  )
  return (
    <section id="architecture" className="band">
      <div className="wrap">
        <h2>Written from scratch. No Python, no PyTorch.</h2>
        <p className="sub">One program of about 2 MB holds the app server, the planner and the engine. Each picture runs in its own process, so memory goes back to Windows when it ends.</p>
        <figure className="sheet">
          <svg viewBox="0 0 1100 330" role="img" aria-label="How Rope is built: the app in the browser talks to rope serve; the planner uses the probe and the catalog; the engine runs the kernels on the processor or the NVIDIA card">
            <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" className="d-arrow" /></marker></defs>
            <g className="d-line" markerEnd="url(#ah)">
              <path d="M230 75 H298" /><path d="M520 75 H588" /><path d="M810 75 H868" />
              <path d="M700 110 V196" /><path d="M410 266 H555 V95 H586" /><path d="M980 110 V196" />
            </g>
            {box(20, 40, 210, 'App in the browser', 'gallery · previews')}
            {box(300, 40, 220, 'rope serve', 'local · one job')}
            {box(590, 40, 220, 'Planner', 'fit · steps · time', true)}
            {box(870, 40, 210, 'Engine (Rust)', 'SD · SDXL · FLUX')}
            {box(170, 232, 240, 'Probe (C)', 'CPU · RAM · GPU · disk')}
            {box(590, 198, 220, 'Catalog', '17 models · SHA-256')}
            {box(870, 198, 210, 'Kernels (C, CUDA)', 'AVX2 · SSE4.1 · CUDA')}
          </svg>
        </figure>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ install */
function Install() {
  const [copied, setCopied] = useState(false)
  return (
    <section id="install">
      <div className="wrap install">
        <div>
          <h2>Two minutes to your first picture.</h2>
          <ol className="steps">
            <li><b>Download Rope-Setup.exe.</b> {SETUP_MB} MB: the program and the app. The model comes next, chosen for your laptop.</li>
            <li><b>Open it.</b> Rope is not code-signed yet, so Windows shows "Windows protected your PC". Select <i>More info</i>, then <i>Run anyway</i>. It installs for you only, without administrator rights.</li>
            <li><b>Let Rope choose the model.</b> The setup reads the laptop, shows the model that fits and its download size, and asks before it downloads.</li>
            <li><b>Start Rope from the Start menu.</b> It opens in your browser and works offline. To remove it: Settings → Apps → Rope → Uninstall.</li>
          </ol>
        </div>
        <div className="slip">
          <p className="slip-head">WHAT YOU NEED</p>
          <dl>
            <dt>System</dt><dd>Windows 10 or 11, 64-bit</dd>
            <dt>Memory</dt><dd>4 GB to start, 8 GB recommended</dd>
            <dt>Disk</dt><dd>3 to 15 GB, by model</dd>
            <dt>Graphics</dt><dd>Not needed; NVIDIA used if present</dd>
            <dt>Internet</dt><dd>Once, for the model</dd>
          </dl>
          <a className="btn btn-primary btn-block" href={DOWNLOAD}><Download size={18} aria-hidden /> Download Rope {VERSION}</a>
          {!SETUP_SHA256.startsWith('__') && (
            <button className="sha" onClick={() => { navigator.clipboard?.writeText(SETUP_SHA256).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500) }, () => {}) }}
              aria-label="Copy the SHA-256 fingerprint of Rope-Setup.exe">
              <ShieldCheck size={15} aria-hidden /> <span>SHA-256 {SETUP_SHA256}</span> <em>{copied ? 'copied' : 'copy'}</em>
            </button>
          )}
          <p className="slip-foot">macOS is not supported yet. On Linux, build the command-line program from source.</p>
        </div>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ questions */
const FAQ = [
  ['Is Rope free?', 'Yes. Rope is open source under the MIT licence. The AI models are made by others and have their own licences; the app shows the licence of each model, and some limit how you may use the pictures.'],
  ['Does it need the internet?', 'Only once, to download the model the planner chose. After that Rope works offline. It never sends your prompts or pictures anywhere.'],
  ['My laptop has no graphics card. Will it work?', 'Yes, Rope was built for that. A picture with SD-Turbo takes about 7 to 31 seconds on ordinary 8 GB laptops using only the processor. Bigger models take minutes, and the plan tells you how many before you start.'],
  ['Why does Windows warn me?', 'Rope is not code-signed yet, and Windows warns about unsigned programs it has not seen often. You can check the file: its SHA-256 fingerprint is on this page and on the GitHub release. Company-managed laptops may block it completely.'],
  ['Can I use a model I already have?', 'Yes, if it is a Stable Diffusion 1.x, 2.x, SDXL or FLUX.1-schnell file in .safetensors or .gguf. Paste its path in the app under "Your own model files". Rope does not open .ckpt files, because they can contain hidden code.'],
  ['How good are the time estimates?', 'On 10 runs on real laptops, the plan was within 25% on 8. Laptops with very little free memory are slower; the plan adds time for that. Estimates for NVIDIA RTX laptop cards are still 30–60% off: too short on an RTX 3050, too long on an RTX 2050.'],
]

function Faq() {
  return (
    <section id="faq" className="band">
      <div className="wrap faq">
        <h2>Good to know.</h2>
        <div>{FAQ.map(([q, a], i) => <details key={q} open={i === 0}><summary>{q}</summary><p>{a}</p></details>)}</div>
      </div>
    </section>
  )
}

function Final() {
  return (
    <section className="final">
      <div className="wrap final-grid">
        <figure className="print final-print" style={{ rotate: '-3deg' }}>
          <span className="print-photo"><img src={pic(SHOWCASE[3].file)} alt={SHOWCASE[3].prompt} width={512} height={512} loading="lazy" className="developed" /></span>
          <figcaption className="print-caption">yours next</figcaption>
        </figure>
        <div>
          <h2>Your laptop is enough.</h2>
          <p className="sub">Download Rope, let it read your laptop, and make your first picture in a few minutes.</p>
          <div className="actions">
            <a className="btn btn-primary" href={DOWNLOAD}><MonitorDown size={19} aria-hidden /> Download for Windows</a>
            <a className="link" href="/docs.html">Read the documentation</a>
          </div>
        </div>
      </div>
    </section>
  )
}

export default function Home() {
  return (
    <>
      <Nav />
      <main id="main">
        <Hero />
        <Film />
        <How />
        <Planner />
        <Prints />
        <Does />
        <Status />
        <Built />
        <Install />
        <Faq />
        <Final />
      </main>
      <Footer />
    </>
  )
}
