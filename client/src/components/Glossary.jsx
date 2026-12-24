import { useEffect, useState } from 'react'
import { lookupWikipediaTerm } from '../api/glossary'

const SUGGESTED_TERMS = [
  { group: 'Heart & Vitals', terms: ['Angina', 'Cholesterol', 'Blood pressure', 'Electrocardiography', 'Thalassemia', 'ST depression'] },
  { group: 'Diabetes & Labs', terms: ['Blood sugar', 'Insulin', 'Body mass index', 'Glucose tolerance test', 'Type 2 diabetes'] },
  { group: 'Cancer & Diagnostics', terms: ['Fine-needle aspiration', 'Malignancy', 'Benign tumor', 'Breast cancer'] },
  { group: 'Risk & Metrics', terms: ['Receiver operating characteristic', 'Precision and recall', 'Random forest', 'Logistic regression', 'Support vector machine', 'XGBoost'] },
]

export default function Glossary({ initialTerm = '' }) {
  const [query, setQuery] = useState(initialTerm || 'Angina')
  const [entry, setEntry] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [history, setHistory] = useState([])

  async function handleSearch(termToSearch) {
    const target = (termToSearch ?? query).trim()
    if (!target) return
    setQuery(target)
    setLoading(true)
    setError(null)
    try {
      const result = await lookupWikipediaTerm(target)
      setEntry(result)
      setHistory((prev) => [result.title, ...prev.filter((t) => t !== result.title)].slice(0, 6))
    } catch (err) {
      setError(err.message || 'Lookup failed.')
      setEntry(null)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (!initialTerm) return
    let active = true
    lookupWikipediaTerm(initialTerm)
      .then((result) => {
        if (!active) return
        setQuery(initialTerm)
        setEntry(result)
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

  function onFormSubmit(e) {
    e.preventDefault()
    handleSearch(query)
  }

  return (
    <div className="space-y-6">
      <section className="glass-card rounded-[18px] p-6">
        <h2 className="text-[21px] font-semibold tracking-[0.15px] text-[#1d1d1f]">
          Medical &amp; Risk Glossary
        </h2>
        <p className="mt-1 text-xs text-[#7a7a7a]">
          Look up any medical term, lab test, or evaluation metric without leaving the workbench.
        </p>

        <form onSubmit={onFormSubmit} className="mt-4 flex flex-col gap-2.5 sm:flex-row">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Type any term (e.g., Cholesterol, Thalassemia, ROC-AUC)..."
            className="flex-1 rounded-full border border-[#d2d2d7] bg-white/90 px-4 py-2 text-sm text-[#1d1d1f] focus:border-[#0071e3] focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading}
            className="rounded-full bg-[#0066cc] px-6 py-2 text-sm font-medium text-white transition-colors hover:bg-[#0071e3] disabled:opacity-60"
          >
            {loading ? 'Searching...' : 'Look Up Term'}
          </button>
        </form>

        {history.length > 0 ? (
          <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs">
            <span className="text-[#7a7a7a]">Recent:</span>
            {history.map((h) => (
              <button
                key={h}
                type="button"
                onClick={() => handleSearch(h)}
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
              Looking up definition...
            </div>
          ) : error ? (
            <div className="rounded-[12px] bg-[#ff3b30]/10 p-5 text-sm text-[#d70015]">
              {error}
            </div>
          ) : entry ? (
            <div className="space-y-4">
              <div className="flex items-start justify-between gap-4">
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
                {entry.thumbnail ? (
                  <img
                    src={entry.thumbnail}
                    alt={entry.title}
                    className="h-20 w-20 shrink-0 rounded-[12px] border border-[#e0e0e0] object-cover"
                  />
                ) : null}
              </div>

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
                        onClick={() => handleSearch(rel)}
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
                    Read full article &rarr;
                  </a>
                </div>
              ) : null}
            </div>
          ) : (
            <div className="rounded-[12px] bg-[#f5f5f7]/70 p-10 text-center">
              <p className="text-sm text-[#333333]">
                Click any suggested term on the right or type a medical/statistical word above
                to see its definition right here.
              </p>
            </div>
          )}
        </section>

        <aside className="glass-card space-y-4 rounded-[18px] p-6 lg:col-span-5">
          <h3 className="text-base font-semibold text-[#1d1d1f]">
            Common Terms in This App
          </h3>
          {SUGGESTED_TERMS.map((section) => (
            <div key={section.group} className="space-y-2">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-[#7a7a7a]">
                {section.group}
              </p>
              <div className="flex flex-wrap gap-1.5">
                {section.terms.map((term) => (
                  <button
                    key={term}
                    type="button"
                    onClick={() => handleSearch(term)}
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
