import { useEffect, useState } from 'react'
import { lookupMedicationOpenFDA, lookupWikipediaTerm } from '../api/glossary'

const SUGGESTED_TERMS = [
  { group: 'Heart & Vitals', terms: ['Electrocardiography', 'Angina', 'Cholesterol', 'Blood pressure', 'Thalassemia', 'ST depression'] },
  { group: 'Diabetes & Labs', terms: ['Insulin', 'Blood sugar', 'Body mass index', 'Glucose tolerance test', 'Type 2 diabetes'] },
  { group: 'Cancer & Diagnostics', terms: ['Fine-needle aspiration', 'Malignancy', 'Benign tumor', 'Breast cancer'] },
  { group: 'Risk & Metrics', terms: ['Receiver operating characteristic', 'Precision and recall', 'Random forest', 'Logistic regression', 'Support vector machine', 'XGBoost'] },
]

const SUGGESTED_MEDS = [
  { group: 'Cardiovascular', terms: ['Atorvastatin', 'Aspirin', 'Lisinopril', 'Metoprolol'] },
  { group: 'Diabetes Care', terms: ['Metformin', 'Insulin', 'Glipizide'] },
  { group: 'Oncology', terms: ['Tamoxifen', 'Anastrozole'] },
]

export default function Glossary({ initialTerm = '' }) {
  const [mode, setMode] = useState('terms')
  const [query, setQuery] = useState(initialTerm || 'Electrocardiography')
  const [entry, setEntry] = useState(null)
  const [medEntry, setMedEntry] = useState(null)
  const [activeMediaIdx, setActiveMediaIdx] = useState(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [history, setHistory] = useState([])

  async function handleSearch(termToSearch, targetMode = mode) {
    const target = (termToSearch ?? query).trim()
    if (!target) return
    setQuery(target)
    setLoading(true)
    setError(null)
    try {
      if (targetMode === 'medications') {
        const res = await lookupMedicationOpenFDA(target)
        setMedEntry(res)
        setEntry(null)
        setHistory((prev) => [res.brandName, ...prev.filter((t) => t !== res.brandName)].slice(0, 6))
      } else {
        const result = await lookupWikipediaTerm(target)
        setEntry(result)
        setMedEntry(null)
        setActiveMediaIdx(0)
        setHistory((prev) => [result.title, ...prev.filter((t) => t !== result.title)].slice(0, 6))
      }
    } catch (err) {
      setError(err.message || 'Lookup failed.')
      setEntry(null)
      setMedEntry(null)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    const startTerm = initialTerm || 'Electrocardiography'
    let active = true
    lookupWikipediaTerm(startTerm)
      .then((result) => {
        if (!active) return
        setMode('terms')
        setQuery(startTerm)
        setEntry(result)
        setMedEntry(null)
        setActiveMediaIdx(0)
        setError(null)
        setHistory((prev) => [result.title, ...prev.filter((t) => t !== result.title)].slice(0, 6))
      })
      .catch((err) => {
        if (active) setError(err.message || 'Lookup failed.')
      })
    return () => {
      active = false
    }
  }, [initialTerm])

  function handleModeSwitch(nextMode) {
    setMode(nextMode)
    setError(null)
    if (nextMode === 'medications') {
      handleSearch('Atorvastatin', 'medications')
    } else {
      handleSearch('Electrocardiography', 'terms')
    }
  }

  function onFormSubmit(e) {
    e.preventDefault()
    handleSearch(query, mode)
  }

  const mediaList = entry?.media || []
  const activeMedia = mediaList[Math.min(activeMediaIdx, Math.max(0, mediaList.length - 1))]

  return (
    <div className="space-y-6">
      <section className="glass-card rounded-[18px] p-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-[21px] font-semibold tracking-[0.15px] text-[#1d1d1f]">
              Medical, Visual &amp; Medication Glossary
            </h2>
            <p className="mt-1 text-xs text-[#7a7a7a]">
              Explore definitions, live medical animations, clinical diagrams, and FDA medication labels.
            </p>
          </div>
          <div className="inline-flex rounded-full bg-[#f5f5f7] p-0.5">
            <button
              type="button"
              onClick={() => handleModeSwitch('terms')}
              className={`rounded-full px-3.5 py-1.5 text-xs font-medium transition-colors ${
                mode === 'terms' ? 'bg-white text-[#1d1d1f]' : 'text-[#7a7a7a]'
              }`}
            >
              Medical Terms
            </button>
            <button
              type="button"
              onClick={() => handleModeSwitch('medications')}
              className={`rounded-full px-3.5 py-1.5 text-xs font-medium transition-colors ${
                mode === 'medications' ? 'bg-white text-[#1d1d1f]' : 'text-[#7a7a7a]'
              }`}
            >
              Medications (FDA)
            </button>
          </div>
        </div>

        <form onSubmit={onFormSubmit} className="mt-4 flex flex-col gap-2.5 sm:flex-row">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={
              mode === 'medications'
                ? 'Type a medication (e.g., Atorvastatin, Metformin, Tamoxifen)...'
                : 'Type any term (e.g., Electrocardiography, Insulin, Thalassemia)...'
            }
            className="flex-1 rounded-full border border-[#d2d2d7] bg-white/90 px-4 py-2 text-sm text-[#1d1d1f] focus:border-[#0071e3] focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading}
            className="rounded-full bg-[#0066cc] px-6 py-2 text-sm font-medium text-white transition-colors hover:bg-[#0071e3] disabled:opacity-60"
          >
            {loading ? 'Searching...' : 'Look Up'}
          </button>
        </form>

        {history.length > 0 ? (
          <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs">
            <span className="text-[#7a7a7a]">Recent:</span>
            {history.map((h) => (
              <button
                key={h}
                type="button"
                onClick={() => handleSearch(h, mode)}
                className="rounded-full bg-white/80 px-2.5 py-0.5 text-[#333333] ring-1 ring-[#e0e0e0] hover:text-[#0066cc]"
              >
                {h}
              </button>
            ))}
          </div>
        ) : null}
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="glass-card rounded-[18px] p-6 lg:col-span-7">
          {loading ? (
            <div className="rounded-[12px] bg-[#f5f5f7]/70 p-10 text-center text-sm text-[#7a7a7a]">
              Loading {mode === 'medications' ? 'FDA medication label...' : 'definition and animations...'}
            </div>
          ) : error ? (
            <div className="rounded-[12px] bg-[#ff3b30]/10 p-5 text-sm text-[#d70015]">
              {error}
            </div>
          ) : medEntry ? (
            <div className="space-y-4">
              <div>
                <span className="rounded-full bg-[#0066cc]/10 px-2.5 py-0.5 text-[10px] font-semibold uppercase text-[#0066cc]">
                  OpenFDA Official Drug Label
                </span>
                <h3 className="mt-2 text-[24px] font-semibold leading-tight text-[#1d1d1f]">
                  {medEntry.brandName}
                </h3>
                {medEntry.genericName ? (
                  <p className="mt-0.5 text-xs text-[#7a7a7a]">
                    Generic: {medEntry.genericName}
                    {medEntry.manufacturer ? ` · ${medEntry.manufacturer}` : ''}
                  </p>
                ) : null}
              </div>

              {medEntry.purpose ? (
                <div className="rounded-[12px] bg-[#fafafc] p-4">
                  <p className="text-xs font-semibold uppercase tracking-wider text-[#7a7a7a]">
                    Indications &amp; Purpose
                  </p>
                  <p className="mt-1.5 text-sm leading-relaxed text-[#333333]">
                    {medEntry.purpose}
                  </p>
                </div>
              ) : null}

              {medEntry.warnings ? (
                <div className="rounded-[12px] bg-[#ff9500]/10 p-4">
                  <p className="text-xs font-semibold uppercase tracking-wider text-[#b25000]">
                    Key Warnings &amp; Precautions
                  </p>
                  <p className="mt-1.5 text-sm leading-relaxed text-[#333333]">
                    {medEntry.warnings}
                  </p>
                </div>
              ) : null}

              {medEntry.dosage ? (
                <div className="rounded-[12px] bg-[#f5f5f7] p-4">
                  <p className="text-xs font-semibold uppercase tracking-wider text-[#7a7a7a]">
                    Dosage &amp; Administration Summary
                  </p>
                  <p className="mt-1.5 text-sm leading-relaxed text-[#333333]">
                    {medEntry.dosage}
                  </p>
                </div>
              ) : null}
            </div>
          ) : entry ? (
            <div className="space-y-5">
              <div>
                <h3 className="text-[24px] font-semibold leading-tight tracking-[-0.3px] text-[#1d1d1f]">
                  {entry.title}
                </h3>
                {entry.description ? (
                  <p className="mt-1 text-xs font-medium uppercase tracking-wider text-[#0066cc]">
                    {entry.description}
                  </p>
                ) : null}
              </div>

              {activeMedia ? (
                <div className="overflow-hidden rounded-[14px] border border-[#e0e0e0] bg-[#ffffff]">
                  <div className="flex items-center justify-between border-b border-[#f0f0f0] bg-[#fafafc] px-4 py-2">
                    <div className="flex items-center gap-2">
                      {activeMedia.isAnimated ? (
                        <span className="inline-flex items-center gap-1 rounded-full bg-[#34c759]/15 px-2.5 py-0.5 text-[10px] font-semibold uppercase text-[#1b7a34]">
                          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#34c759]" />
                          Live Animation
                        </span>
                      ) : (
                        <span className="rounded-full bg-[#0066cc]/10 px-2.5 py-0.5 text-[10px] font-semibold uppercase text-[#0066cc]">
                          Diagram
                        </span>
                      )}
                      <span className="line-clamp-1 text-xs font-medium text-[#333333]">
                        {activeMedia.title}
                      </span>
                    </div>
                    {mediaList.length > 1 ? (
                      <span className="tabular-nums shrink-0 text-[11px] text-[#7a7a7a]">
                        {activeMediaIdx + 1} / {mediaList.length}
                      </span>
                    ) : null}
                  </div>

                  <div className="flex max-h-[300px] items-center justify-center bg-white p-4">
                    <img
                      src={activeMedia.url}
                      alt={activeMedia.title}
                      className="max-h-[260px] w-auto rounded-[8px] object-contain"
                    />
                  </div>

                  {mediaList.length > 1 ? (
                    <div className="flex items-center gap-2 overflow-x-auto border-t border-[#f0f0f0] bg-[#fafafc] px-3 py-2">
                      {mediaList.map((m, idx) => (
                        <button
                          key={m.url}
                          type="button"
                          onClick={() => setActiveMediaIdx(idx)}
                          className={`relative h-12 w-12 shrink-0 overflow-hidden rounded-[8px] border transition-all ${
                            idx === activeMediaIdx
                              ? 'border-[#0066cc] ring-2 ring-[#0066cc]/30'
                              : 'border-[#e0e0e0] opacity-70 hover:opacity-100'
                          }`}
                        >
                          <img
                            src={m.thumb}
                            alt={m.title}
                            className="h-full w-full object-cover"
                          />
                          {m.isAnimated ? (
                            <span className="absolute bottom-0.5 right-0.5 rounded bg-black/70 px-1 text-[8px] font-bold text-white">
                              GIF
                            </span>
                          ) : null}
                        </button>
                      ))}
                    </div>
                  ) : null}
                </div>
              ) : null}

              <p className="text-[15px] leading-[1.6] text-[#333333]">{entry.extract}</p>

              {entry.related.length > 0 ? (
                <div className="border-t border-[#f0f0f0] pt-3">
                  <p className="text-xs font-semibold uppercase tracking-wider text-[#7a7a7a]">
                    Related Terms
                  </p>
                  <div className="mt-2 flex flex-wrap gap-2">
                    {entry.related.map((rel) => (
                      <button
                        key={rel}
                        type="button"
                        onClick={() => handleSearch(rel, 'terms')}
                        className="rounded-full bg-[#f5f5f7] px-3 py-1 text-xs font-medium text-[#1d1d1f] transition-colors hover:bg-[#0066cc] hover:text-white"
                      >
                        {rel}
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}

              {entry.url ? (
                <div className="pt-1">
                  <a
                    href={entry.url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-xs font-medium text-[#0066cc] hover:underline"
                  >
                    Read full reference &rarr;
                  </a>
                </div>
              ) : null}
            </div>
          ) : null}
        </section>

        <aside className="glass-card space-y-4 rounded-[18px] p-6 lg:col-span-5">
          <h3 className="text-base font-semibold text-[#1d1d1f]">
            {mode === 'medications' ? 'Common Medications' : 'Common Terms in This App'}
          </h3>
          {(mode === 'medications' ? SUGGESTED_MEDS : SUGGESTED_TERMS).map((section) => (
            <div key={section.group} className="space-y-2">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-[#7a7a7a]">
                {section.group}
              </p>
              <div className="flex flex-wrap gap-1.5">
                {section.terms.map((term) => (
                  <button
                    key={term}
                    type="button"
                    onClick={() => handleSearch(term, mode)}
                    className="rounded-full border border-[#d2d2d7] bg-white/80 px-3 py-1 text-xs font-medium text-[#1d1d1f] transition-colors hover:border-[#0066cc] hover:text-[#0066cc]"
                  >
                    {term}
                  </button>
                ))}
              </div>
            </div>
          ))}
        </aside>
      </div>
    </div>
  )
}
