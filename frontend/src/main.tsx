import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import './index.css'
import { HOSTED } from './lib/hosted'
import Nav from './components/Nav'
import Home from './pages/Home'
import Calibrate from './pages/Calibrate'
import MatchView from './pages/MatchView'
import Train, { TrainHome } from './pages/Train'
import Upload from './pages/Upload'
import HowItWorks from './pages/HowItWorks'
import Label from './pages/Label'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <Nav />
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/matches/:id" element={<MatchView />} />
        {!HOSTED && <Route path="/matches/:id/calibrate" element={<Calibrate />} />}
        {!HOSTED && <Route path="/matches/:id/label" element={<Label />} />}
        {!HOSTED && <Route path="/train" element={<TrainHome />} />}
        {!HOSTED && <Route path="/train/:id" element={<Train />} />}
        {!HOSTED && <Route path="/upload" element={<Upload />} />}
        <Route path="/how-it-works" element={<HowItWorks />} />
      </Routes>
    </BrowserRouter>
  </StrictMode>,
)
