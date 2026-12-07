import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { MotionConfig } from 'framer-motion'
import './styles.css'
import './theme-paper.css'   // the website's paper look, layered over styles.css (DESIGN.md)
import App from './App'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {/* reducedMotion "user": Framer Motion skips transform / layout animation when the OS asks for less motion */}
    <MotionConfig reducedMotion="user">
      <App />
    </MotionConfig>
  </StrictMode>,
)
