// Facts the page states. One place, so the page and the README never disagree.
// was: export const VERSION = '0.1.2'
export const VERSION = '0.1.3'
export const REPO = 'https://github.com/jayaprakash-pixel/rope'
export const DOWNLOAD = `${REPO}/releases/latest/download/Rope-Setup.exe`
export const RELEASES = `${REPO}/releases`
// was: export const SETUP_MB = '2.5'
export const SETUP_MB = '2.7'
// sha256 of the released Rope-Setup.exe (filled at release time by the build)
// was: export const SETUP_SHA256 = 'e0385ebef44876267d8366d357270bfeaa62ba93a821ea07beeab09b3201e9ab'  (0.1.2)
export const SETUP_SHA256 = '9fe2f8dab2d5c0b082b7da63233f72b26d611681687cf577af203489f7ece306'

export const reducedMotion = () => typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
