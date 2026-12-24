import { useEffect, useState } from 'react'
import { fetchDiseases } from './api/client'
import Glossary from './components/Glossary'
import ModelBenchmarks from './components/ModelBenchmarks'
import RiskAssessment from './components/RiskAssessment'
import VisualTrends from './components/VisualTrends'

export default function App() {
  const [tab, setTab] = useState('predict')
  const [glossaryTerm, setGlossaryTerm] = useState('')
  const [diseases, setDiseases] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  function handleOpenGlossary(term) {
    setGlossaryTerm(term)
    setTab('glossary')
  }

  useEffect(() => {
    let active = true
    fetchDiseases()
      .then((diseaseList) => {
        if (!active) return
        setDiseases(diseaseList)
      })
      .catch((err) => {
        if (active) setError(err.message || 'Unable to connect to prediction API.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  return (
    <div className="min-h-screen text-[#1d1d1f]">
      {/* Apple Global Nav Bar */}
      <div className="no-print bg-[#000000]/90 text-white backdrop-blur-md">
        <div className="mx-auto flex h-11 max-w-6xl items-center px-4 text-xs tracking-[-0.12px] sm:px-6">
          <span className="font-medium text-white">
            Clinical Risk Workbench
          </span>
        </div>
      </div>

      {/* Apple Frosted Sub-Nav */}
      <header className="no-print sticky top-0 z-20 border-b border-white/60 bg-white/65 backdrop-blur-xl">
        <div className="mx-auto flex max-w-6xl flex-col gap-3 px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div>
            <h1 className="text-[21px] font-semibold leading-[1.19] tracking-[0.231px] text-[#1d1d1f]">
              Disease Prediction
            </h1>
          </div>

          <nav className="inline-flex rounded-full bg-[#e0e0e0]/70 p-0.5">
            <button
              type="button"
              onClick={() => setTab('predict')}
              className={`rounded-full px-4 py-1.5 text-xs font-medium tracking-[-0.12px] transition-colors ${
                tab === 'predict'
                  ? 'bg-[#ffffff] text-[#1d1d1f]'
                  : 'text-[#333333] hover:text-[#1d1d1f]'
              }`}
            >
              Risk Assessment
            </button>
            <button
              type="button"
              onClick={() => setTab('benchmarks')}
              className={`rounded-full px-4 py-1.5 text-xs font-medium tracking-[-0.12px] transition-colors ${
                tab === 'benchmarks'
                  ? 'bg-[#ffffff] text-[#1d1d1f]'
                  : 'text-[#333333] hover:text-[#1d1d1f]'
              }`}
            >
              Model Benchmarks
            </button>
            <button
              type="button"
              onClick={() => setTab('trends')}
              className={`rounded-full px-4 py-1.5 text-xs font-medium tracking-[-0.12px] transition-colors ${
                tab === 'trends'
                  ? 'bg-[#ffffff] text-[#1d1d1f]'
                  : 'text-[#333333] hover:text-[#1d1d1f]'
              }`}
            >
              Visual Trends
            </button>
            <button
              type="button"
              onClick={() => setTab('glossary')}
              className={`rounded-full px-4 py-1.5 text-xs font-medium tracking-[-0.12px] transition-colors ${
                tab === 'glossary'
                  ? 'bg-[#ffffff] text-[#1d1d1f]'
                  : 'text-[#333333] hover:text-[#1d1d1f]'
              }`}
            >
              Glossary
            </button>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
        {loading ? (
          <div className="glass-card rounded-[18px] p-12 text-center text-sm text-[#7a7a7a]">
            Loading clinical datasets and model registry...
          </div>
        ) : error ? (
          <div className="glass-card rounded-[18px] border border-[#ff453a]/30 p-6 text-sm text-[#1d1d1f]">
            <p className="font-semibold text-[#d70015]">Backend Connection Error</p>
            <p className="mt-1 text-[#333333]">{error}</p>
            <p className="mt-3 text-xs text-[#7a7a7a]">
              Start the FastAPI server with:{' '}
              <code className="rounded-[5px] bg-[#f5f5f7] px-2 py-0.5 text-[#1d1d1f]">
                .venv\Scripts\uvicorn.exe backend.app.main:app --port 8000
              </code>
            </p>
          </div>
        ) : tab === 'predict' ? (
          <RiskAssessment diseases={diseases} onOpenGlossary={handleOpenGlossary} />
        ) : tab === 'benchmarks' ? (
          <ModelBenchmarks diseases={diseases} />
        ) : tab === 'trends' ? (
          <VisualTrends diseases={diseases} />
        ) : (
          <Glossary initialTerm={glossaryTerm} />
        )}
      </main>
    </div>
  )
}
