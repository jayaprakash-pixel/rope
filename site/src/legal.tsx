import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './styles.css'
import Nav, { Footer } from './components/Nav'
import { REPO } from './site'

// Terms of Use and Privacy Policy. One component, two pages (terms.html, privacy.html set data-page on <body>).
// They describe what Rope really does; keep them in step with the product.
const UPDATED = '2 December 2026'
const ISSUES = `${REPO}/issues`

function Terms() {
  return (
    <article className="doc">
      <h1>Terms of Use</h1>
      <p className="meta">Updated {UPDATED}</p>
      <p>These terms cover the Rope program (the "Software"), its installer, and this website (the "Site"). By downloading, installing or using Rope, you agree to them. If you do not agree, do not use Rope.</p>

      <h2 id="licence">1. Licence of the Software</h2>
      <p>Rope is open-source software under the <a href={`${REPO}/blob/main/LICENSE`} target="_blank" rel="noreferrer">MIT licence</a>. You may use, copy, change and share it under that licence. If these terms and the MIT licence disagree about the Software's source code, the MIT licence applies.</p>

      <h2 id="models">2. AI models are made by others</h2>
      <p>Rope does not include AI models. When you ask it to, it downloads models made and published by others (for example Stability AI and Black Forest Labs, through Hugging Face), or it opens model files you already have. Each model has its own licence, which the app shows next to the model. You must follow the licence of every model you use, including any limits on commercial use and on the content you may make. Rope's authors do not own these models and do not grant you any rights to them.</p>

      <h2 id="use">3. Your pictures and your responsibility</h2>
      <p>You choose the prompts and you own the responsibility for what you make with Rope and how you use it. Do not use Rope to make or share content that is illegal where you live, that infringes the rights of others, that sexualises minors, that harasses or deceives people (for example fake pictures of real people presented as real), or that breaks a model's licence.</p>
      <p>AI pictures can be wrong, biased or unexpected. Check a picture before you rely on it or publish it.</p>

      <h2 id="files">4. Model files you add</h2>
      <p>If you add your own model file, you confirm that you have the right to use it. Rope checks files before first use (SHA-256 for catalog models, and a safety scan of the contents) and opens only <code>.safetensors</code> and <code>.gguf</code> files. These checks lower the risk; they cannot prove that a file is safe or lawful.</p>

      <h2 id="estimates">5. Time and memory estimates</h2>
      <p>Rope estimates how long a picture will take and how much memory it needs. These are estimates from measurements on other laptops. Your real time can be longer or shorter, for example on battery or with other programs open.</p>

      <h2 id="unsigned">6. Installer</h2>
      <p>The installer is not code-signed yet, so Windows may show a warning before it runs. Download Rope only from this Site or from the <a href={`${REPO}/releases`} target="_blank" rel="noreferrer">official GitHub releases</a>, and compare the file's SHA-256 fingerprint with the one published there.</p>

      <h2 id="warranty">7. No warranty</h2>
      <p>Rope and the Site are provided "as is" and "as available", without warranty of any kind, express or implied, including fitness for a particular purpose, accuracy and non-infringement. Use of AI models can put a high load on your processor, graphics card, memory and disk; you use Rope at your own risk.</p>

      <h2 id="liability">8. Limitation of liability</h2>
      <p>To the extent the law allows, Rope's authors are not liable for any damage or loss from using or not being able to use Rope or the Site, including lost data, damage to devices, or claims about content you made. Some places do not allow these limits; there, they apply as far as the law allows.</p>

      <h2 id="changes">9. Changes</h2>
      <p>We may update these terms. The date at the top shows the latest version. If you keep using Rope after a change, the new terms apply.</p>

      <h2 id="contact">10. Contact</h2>
      <p>Questions or problems: open an issue at <a href={ISSUES} target="_blank" rel="noreferrer">github.com/jayaprakash-pixel/rope/issues</a>.</p>
    </article>
  )
}

function Privacy() {
  return (
    <article className="doc">
      <h1>Privacy Policy</h1>
      <p className="meta">Updated {UPDATED}</p>
      <p>Short version: <b>Rope runs on your laptop and sends nothing about you or your pictures to us.</b> We have no account system, no analytics and no servers that receive your data. This page explains the few places where data does move.</p>

      <h2 id="program">1. The Rope program</h2>
      <ul>
        <li><b>Prompts, pictures and settings stay on your laptop</b>, in <code>%LOCALAPPDATA%\Rope</code>. Rope does not upload them.</li>
        <li><b>No telemetry.</b> Rope does not collect usage data, crash reports or device data, and it has no account.</li>
        <li><b>Hardware reading stays local.</b> Rope reads your processor, memory, graphics card, disk and power state to plan each picture. It keeps this on the laptop and does not send it anywhere.</li>
        <li><b>The app server is local.</b> The Rope app runs in your browser but talks only to the program on your own laptop (<code>127.0.0.1</code>). It refuses requests from other computers and from other websites.</li>
      </ul>

      <h2 id="downloads">2. Model downloads</h2>
      <p>When you ask Rope to download a model, it connects to <b>Hugging Face</b> (huggingface.co) and its file servers to fetch that file, the same way a browser download does. Hugging Face receives your IP address and the name of the file, under the <a href="https://huggingface.co/privacy" target="_blank" rel="noreferrer">Hugging Face privacy policy</a>. Rope sends no other data with the download. After the download Rope works offline.</p>

      <h2 id="site">3. This website</h2>
      <ul>
        <li>The Site is hosted by <b>Vercel</b>. Like any web host, Vercel processes technical request data (such as IP address, browser type and the page requested) to deliver the pages and protect the service, under the <a href="https://vercel.com/legal/privacy-policy" target="_blank" rel="noreferrer">Vercel privacy policy</a>. We do not add analytics or tracking to the Site.</li>
        <li><b>No cookies.</b> The Site stores one setting in your browser's local storage: your light or dark theme choice (<code>rope-theme</code>). It never leaves your browser. You can clear it in your browser settings.</li>
        <li>Fonts, pictures and the demo video are served from the Site itself; the Site loads nothing from third-party trackers or font services.</li>
      </ul>

      <h2 id="github">4. GitHub</h2>
      <p>The installer download and the source code are hosted on <b>GitHub</b>. If you download a release or open an issue, GitHub processes that under the <a href="https://docs.github.com/site-policy/privacy-policies/github-general-privacy-statement" target="_blank" rel="noreferrer">GitHub privacy statement</a>. Issues you open are public; do not put personal information in them.</p>

      <h2 id="rights">5. Your choices</h2>
      <p>Because we do not collect personal data, we hold none to show, change or delete. To remove everything Rope stored on your laptop, uninstall it (Settings → Apps → Rope) and answer "yes" when it asks to delete your pictures and models, or delete <code>%LOCALAPPDATA%\Rope</code>.</p>

      <h2 id="children">6. Children</h2>
      <p>Rope is not made for children under 13, and we do not knowingly collect data from anyone.</p>

      <h2 id="changes">7. Changes</h2>
      <p>If Rope ever starts to send data anywhere, we will change this page first and say so in the release notes. The date at the top shows the latest version.</p>

      <h2 id="contact">8. Contact</h2>
      <p>Questions: open an issue at <a href={ISSUES} target="_blank" rel="noreferrer">github.com/jayaprakash-pixel/rope/issues</a>.</p>
    </article>
  )
}

function Legal() {
  const page = document.body.dataset.page
  return (
    <>
      <Nav home={false} />
      <main id="main" className="wrap legal">{page === 'privacy' ? <Privacy /> : <Terms />}</main>
      <Footer />
    </>
  )
}

createRoot(document.getElementById('root')!).render(<StrictMode><Legal /></StrictMode>)
