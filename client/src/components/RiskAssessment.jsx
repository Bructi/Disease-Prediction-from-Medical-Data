import { useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  PolarAngleAxis,
  PolarGrid,
  Radar,
  RadarChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { fetchCounterfactual, runBatchPrediction, runPrediction } from '../api/client'
import { lookupWikipediaTerm } from '../api/glossary'

const HISTORY_STORAGE_KEY = 'clinical_risk_history_v1'

const ALGORITHM_OPTIONS = [
  { id: 'all', label: 'Compare All 4 Models' },
  { id: 'xgboost', label: 'XGBoost' },
  { id: 'random_forest', label: 'Random Forest' },
  { id: 'logistic_regression', label: 'Logistic Regression' },
  { id: 'svm', label: 'SVM (RBF)' },
]

const CORE_FEATURE_NAMES = {
  heart: ['age', 'sex', 'cp', 'trestbps', 'chol', 'thalach'],
  diabetes: ['glucose', 'bmi', 'age', 'blood_pressure', 'pregnancies'],
  breast_cancer: [
    'mean_radius',
    'mean_texture',
    'mean_perimeter',
    'mean_area',
    'mean_concavity',
    'worst_radius',
  ],
}

function buildModeratePreset(disease) {
  if (!disease) return {}
  const normal = disease.presets.normal
  const high = disease.presets.high_risk
  const result = {}
  for (const spec of disease.feature_specs) {
    const mid = (Number(normal[spec.name]) + Number(high[spec.name])) / 2
    if (spec.type === 'select' || spec.step >= 1) {
      result[spec.name] = Math.round(mid)
    } else {
      const decimals = spec.step <= 0.001 ? 3 : spec.step <= 0.01 ? 2 : 1
      result[spec.name] = Number(mid.toFixed(decimals))
    }
  }
  return result
}

function riskBadgeStyle(tier) {
  if (tier === 'high') return 'bg-[#ff3b30]/10 text-[#d70015]'
  if (tier === 'moderate') return 'bg-[#ff9500]/12 text-[#b25000]'
  return 'bg-[#34c759]/12 text-[#1b7a34]'
}

function barColor(tier) {
  if (tier === 'high') return 'bg-[#ff3b30]'
  if (tier === 'moderate') return 'bg-[#ff9500]'
  return 'bg-[#34c759]'
}

function loadSavedHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY)
    const parsed = raw ? JSON.parse(raw) : []
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

function parseCsvText(text, featureSpecs) {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
  if (lines.length < 2) {
    throw new Error('CSV must include a header row and at least one patient row.')
  }
  const headers = lines[0].split(',').map((h) => h.trim())
  const required = featureSpecs.map((s) => s.name)
  const missingCols = required.filter((col) => !headers.includes(col))
  if (missingCols.length > 0) {
    throw new Error(`Missing required columns: ${missingCols.slice(0, 5).join(', ')}`)
  }

  return lines.slice(1).map((line, idx) => {
    const cells = line.split(',').map((c) => c.trim())
    const row = {}
    for (const col of required) {
      const colIdx = headers.indexOf(col)
      const num = Number(cells[colIdx])
      if (cells[colIdx] === '' || Number.isNaN(num)) {
        throw new Error(`Row ${idx + 1} has invalid numeric value for "${col}".`)
      }
      row[col] = num
    }
    return row
  })
}

function downloadTextFile(filename, content, mimeType = 'text/csv;charset=utf-8;') {
  const blob = new Blob([content], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}

function FeatureControl({ spec, value, onChange, onQuickDefine }) {
  return (
    <div className="rounded-[12px] bg-[#fafafc] p-3.5 ring-1 ring-[#e0e0e0]/70">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <label
            htmlFor={`field-${spec.name}`}
            className="text-xs font-medium text-[#1d1d1f]"
          >
            {spec.label}
          </label>
          <button
            type="button"
            title={`Explain ${spec.label}`}
            onClick={() => onQuickDefine(spec.label)}
            className="no-print inline-flex h-4 w-4 items-center justify-center rounded-full bg-[#e8e8ed] text-[10px] font-semibold text-[#333333] hover:bg-[#0066cc] hover:text-white"
          >
            ?
          </button>
        </div>
        {spec.unit ? (
          <span className="tabular-nums text-[11px] text-[#7a7a7a]">{spec.unit}</span>
        ) : null}
      </div>

      {spec.type === 'select' ? (
        <select
          id={`field-${spec.name}`}
          value={value ?? ''}
          onChange={(e) => onChange(spec.name, e.target.value)}
          className="mt-2 w-full rounded-[9px] border border-[#d2d2d7] bg-white px-2.5 py-1.5 text-sm text-[#1d1d1f] focus:border-[#0071e3] focus:outline-none"
        >
          {spec.options.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
      ) : (
        <div className="mt-2 flex items-center gap-3">
          <input
            type="range"
            aria-label={`${spec.label} slider`}
            min={spec.min}
            max={spec.max}
            step={spec.step}
            value={value === '' || value === undefined ? spec.min : value}
            onChange={(e) => onChange(spec.name, e.target.value)}
            className="no-print h-1.5 flex-1 cursor-pointer accent-[#0066cc]"
          />
          <input
            id={`field-${spec.name}`}
            type="number"
            min={spec.min}
            max={spec.max}
            step={spec.step}
            value={value ?? ''}
            onChange={(e) => onChange(spec.name, e.target.value)}
            className="tabular-nums w-20 rounded-[9px] border border-[#d2d2d7] bg-white px-2 py-1 text-right text-sm font-medium text-[#1d1d1f] focus:border-[#0071e3] focus:outline-none"
          />
        </div>
      )}
    </div>
  )
}

export default function RiskAssessment({ diseases, onOpenGlossary }) {
  const [selectedDiseaseId, setSelectedDiseaseId] = useState(diseases[0]?.id || 'heart')
  const [mode, setMode] = useState('single')
  const [algorithm, setAlgorithm] = useState('all')
  const [activePreset, setActivePreset] = useState('normal')
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [formValues, setFormValues] = useState(() => ({
    ...(diseases[0]?.presets?.normal || {}),
  }))
  const [result, setResult] = useState(null)
  const [counterfactual, setCounterfactual] = useState(null)
  const [error, setError] = useState(null)
  const [submitting, setSubmitting] = useState(false)

  // Batch CSV state
  const [batchResult, setBatchResult] = useState(null)
  const [batchRows, setBatchRows] = useState([])
  const [batchError, setBatchError] = useState(null)
  const [batchLoading, setBatchLoading] = useState(false)

  // Inline glossary popover state
  const [popover, setPopover] = useState(null)

  // Local scenario comparison history
  const [history, setHistory] = useState(loadSavedHistory)
  const [compareA, setCompareA] = useState(0)
  const [compareB, setCompareB] = useState(1)

  const disease = useMemo(
    () => diseases.find((d) => d.id === selectedDiseaseId) || diseases[0],
    [diseases, selectedDiseaseId]
  )

  const { coreSpecs, advancedSpecs } = useMemo(() => {
    if (!disease) return { coreSpecs: [], advancedSpecs: [] }
    const coreSet = new Set(CORE_FEATURE_NAMES[disease.id] || [])
    const core = []
    const advanced = []
    for (const spec of disease.feature_specs) {
      if (coreSet.has(spec.name)) core.push(spec)
      else advanced.push(spec)
    }
    return { coreSpecs: core, advancedSpecs: advanced }
  }, [disease])

  const radarData = useMemo(() => {
    if (!disease) return []
    const norm = (val, spec) => {
      const span = spec.max - spec.min
      if (span <= 0) return 50
      return Math.min(100, Math.max(0, Math.round(((Number(val) - spec.min) / span) * 100)))
    }
    return coreSpecs.map((spec) => ({
      metric: spec.label.split(' (')[0],
      Patient: norm(formValues[spec.name] ?? disease.presets.normal[spec.name], spec),
      Healthy: norm(disease.presets.normal[spec.name], spec),
      HighRisk: norm(disease.presets.high_risk[spec.name], spec),
    }))
  }, [disease, coreSpecs, formValues])

  if (!disease) return null

  function saveScenario(predictionData, featuresSnapshot, labelTag, createdAtIso) {
    const entry = {
      id: createdAtIso,
      timestamp: createdAtIso.slice(11, 16),
      disease: disease.id,
      diseaseName: disease.name.split(' (')[0],
      tag: labelTag,
      probability: predictionData.consensus.probability,
      riskTier: predictionData.consensus.risk_tier,
      positiveVotes: predictionData.consensus.positive_votes,
      totalModels: predictionData.consensus.total_models,
      features: featuresSnapshot,
    }
    setHistory((prev) => {
      const next = [entry, ...prev].slice(0, 8)
      try {
        localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(next))
      } catch {
        // ignore storage quota errors
      }
      return next
    })
  }

  async function executePrediction(
    featuresMap,
    labelTag = activePreset,
    targetDisease = disease,
    targetAlgo = algorithm
  ) {
    setSubmitting(true)
    setError(null)
    try {
      const numericFeatures = {}
      for (const spec of targetDisease.feature_specs) {
        const val = featuresMap[spec.name]
        if (val === '' || val === undefined || Number.isNaN(Number(val))) {
          throw new Error(`Please provide a valid number for ${spec.label}.`)
        }
        numericFeatures[spec.name] = Number(val)
      }
      const data = await runPrediction({
        disease: targetDisease.id,
        algorithm: targetAlgo,
        features: numericFeatures,
      })
      setResult(data)
      saveScenario(data, numericFeatures, labelTag, new Date().toISOString())

      if (data.consensus.probability >= 0.35) {
        fetchCounterfactual({ disease: targetDisease.id, features: numericFeatures })
          .then((cf) => setCounterfactual(cf))
          .catch(() => setCounterfactual(null))
      } else {
        setCounterfactual(null)
      }
    } catch (err) {
      setError(err.message || 'Prediction request failed.')
      setCounterfactual(null)
    } finally {
      setSubmitting(false)
    }
  }

  function handleSelectDisease(nextId) {
    const nextDisease = diseases.find((d) => d.id === nextId)
    setSelectedDiseaseId(nextId)
    setActivePreset('normal')
    setShowAdvanced(false)
    setFormValues(nextDisease ? { ...nextDisease.presets.normal } : {})
    setResult(null)
    setCounterfactual(null)
    setError(null)
    setBatchResult(null)
    setBatchRows([])
    setBatchError(null)
  }

  function handleQuickProfile(profileKey) {
    const nextValues =
      profileKey === 'moderate'
        ? buildModeratePreset(disease)
        : { ...disease.presets[profileKey] }
    setActivePreset(profileKey)
    setFormValues(nextValues)
    executePrediction(nextValues, profileKey)
  }

  function handleInputChange(name, rawValue) {
    setActivePreset('custom')
    setFormValues((prev) => ({
      ...prev,
      [name]: rawValue === '' ? '' : Number(rawValue),
    }))
  }

  function handleSubmit(e) {
    e.preventDefault()
    executePrediction(formValues, activePreset)
  }

  async function handleQuickDefine(term) {
    setPopover({ term, loading: true, data: null, error: null })
    try {
      const data = await lookupWikipediaTerm(term)
      setPopover({ term, loading: false, data, error: null })
    } catch (err) {
      setPopover({ term, loading: false, data: null, error: err.message })
    }
  }

  function handleDownloadTemplate() {
    const cols = disease.feature_specs.map((s) => s.name)
    const normalRow = cols.map((c) => disease.presets.normal[c]).join(',')
    const highRow = cols.map((c) => disease.presets.high_risk[c]).join(',')
    const csv = `${cols.join(',')}\n${normalRow}\n${highRow}\n`
    downloadTextFile(`${disease.id}_sample_patients.csv`, csv)
  }

  async function handleCsvUpload(e) {
    const file = e.target.files?.[0]
    if (!file) return
    setBatchLoading(true)
    setBatchError(null)
    setBatchResult(null)
    try {
      const text = await file.text()
      const parsedRows = parseCsvText(text, disease.feature_specs)
      setBatchRows(parsedRows)
      const data = await runBatchPrediction({
        disease: disease.id,
        algorithm,
        rows: parsedRows,
      })
      setBatchResult(data)
    } catch (err) {
      setBatchError(err.message || 'Batch screening failed.')
    } finally {
      setBatchLoading(false)
      e.target.value = ''
    }
  }

  function handleDownloadScoredCsv() {
    if (!batchResult || batchRows.length === 0) return
    const cols = disease.feature_specs.map((s) => s.name)
    const header = [...cols, 'consensus_probability', 'risk_tier', 'prediction'].join(',')
    const lines = batchResult.results.map((r, idx) => {
      const row = batchRows[idx]
      const featureCells = cols.map((c) => row[c])
      return [
        ...featureCells,
        (r.consensus_probability * 100).toFixed(1) + '%',
        r.risk_tier,
        `"${r.label}"`,
      ].join(',')
    })
    downloadTextFile(`${disease.id}_scored_results.csv`, `${header}\n${lines.join('\n')}\n`)
  }

  function handleClearHistory() {
    setHistory([])
    localStorage.removeItem(HISTORY_STORAGE_KEY)
  }

  const scenarioA = history[compareA]
  const scenarioB = history[compareB]

  return (
    <div className="space-y-6">
      <section className="no-print glass-card rounded-[18px] p-5 sm:p-6">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-[#7a7a7a]">
              1. Choose Condition
            </p>
            <div className="mt-2.5 flex flex-wrap gap-2">
              {diseases.map((d) => {
                const active = d.id === disease.id
                return (
                  <button
                    key={d.id}
                    type="button"
                    onClick={() => handleSelectDisease(d.id)}
                    className={`rounded-full border px-4 py-1.5 text-sm font-medium transition-colors ${
                      active
                        ? 'border-[#0066cc] bg-[#0066cc] text-white'
                        : 'border-[#d2d2d7] bg-[#ffffff] text-[#1d1d1f] hover:border-[#0066cc]'
                    }`}
                  >
                    {d.name.split(' (')[0]}
                  </button>
                )
              })}
            </div>
          </div>

          <div className="flex flex-col items-start gap-2 lg:items-end">
            <p className="text-xs font-semibold uppercase tracking-wider text-[#7a7a7a]">
              2. Mode &amp; Quick-Fill
            </p>
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-full bg-[#f5f5f7] p-0.5">
                <button
                  type="button"
                  onClick={() => setMode('single')}
                  className={`rounded-full px-3 py-1 text-xs font-medium transition-colors ${
                    mode === 'single' ? 'bg-white text-[#1d1d1f]' : 'text-[#7a7a7a]'
                  }`}
                >
                  Single Patient
                </button>
                <button
                  type="button"
                  onClick={() => setMode('batch')}
                  className={`rounded-full px-3 py-1 text-xs font-medium transition-colors ${
                    mode === 'batch' ? 'bg-white text-[#1d1d1f]' : 'text-[#7a7a7a]'
                  }`}
                >
                  Batch CSV
                </button>
              </div>

              {mode === 'single'
                ? [
                    { key: 'normal', label: 'Healthy Sample' },
                    { key: 'moderate', label: 'Borderline Sample' },
                    { key: 'high_risk', label: 'High-Risk Sample' },
                  ].map((p) => {
                    const isSelected = activePreset === p.key
                    return (
                      <button
                        key={p.key}
                        type="button"
                        onClick={() => handleQuickProfile(p.key)}
                        className={`rounded-full px-3.5 py-1.5 text-xs font-medium transition-colors ${
                          isSelected
                            ? 'bg-[#1d1d1f] text-white'
                            : 'bg-[#f5f5f7] text-[#333333] hover:bg-[#e8e8ed]'
                        }`}
                      >
                        {p.label}
                      </button>
                    )
                  })
                : null}
            </div>
          </div>
        </div>
      </section>

      {mode === 'batch' ? (
        <section className="glass-card space-y-5 rounded-[18px] p-6">
          <div className="flex flex-col gap-3 border-b border-[#f0f0f0] pb-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-[20px] font-semibold tracking-[-0.2px] text-[#1d1d1f]">
                Batch CSV Patient Screening
              </h2>
              <p className="mt-0.5 text-xs text-[#7a7a7a]">
                Upload a CSV of up to 500 patients for {disease.name.split(' (')[0]} and
                download scored risk predictions.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={handleDownloadTemplate}
                className="rounded-full bg-[#f5f5f7] px-4 py-2 text-xs font-medium text-[#1d1d1f] hover:bg-[#e8e8ed]"
              >
                Download Sample CSV
              </button>
              <label className="cursor-pointer rounded-full bg-[#0066cc] px-4 py-2 text-xs font-medium text-white hover:bg-[#0071e3]">
                {batchLoading ? 'Scoring...' : 'Upload Patient CSV'}
                <input
                  type="file"
                  accept=".csv,text/csv"
                  onChange={handleCsvUpload}
                  className="hidden"
                />
              </label>
            </div>
          </div>

          {batchError ? (
            <div className="rounded-[11px] bg-[#ff3b30]/10 p-4 text-sm text-[#d70015]">
              {batchError}
            </div>
          ) : null}

          {batchResult ? (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-[14px] bg-[#f5f5f7] p-4">
                <div className="flex flex-wrap gap-4 text-xs">
                  <span className="font-semibold text-[#1d1d1f]">
                    Scored {batchResult.total_rows} patients
                  </span>
                  <span className="text-[#1b7a34]">
                    Low: <strong>{batchResult.tier_counts.low}</strong>
                  </span>
                  <span className="text-[#b25000]">
                    Moderate: <strong>{batchResult.tier_counts.moderate}</strong>
                  </span>
                  <span className="text-[#d70015]">
                    High: <strong>{batchResult.tier_counts.high}</strong>
                  </span>
                </div>
                <button
                  type="button"
                  onClick={handleDownloadScoredCsv}
                  className="rounded-full bg-[#1d1d1f] px-4 py-1.5 text-xs font-medium text-white hover:bg-[#333333]"
                >
                  Download Scored CSV
                </button>
              </div>

              <div className="max-h-80 overflow-auto rounded-[12px] border border-[#e0e0e0]">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#fafafc] text-[#7a7a7a]">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Row</th>
                      <th className="px-4 py-2.5 font-medium">Prediction</th>
                      <th className="px-4 py-2.5 text-right font-medium">Probability</th>
                      <th className="px-4 py-2.5 text-right font-medium">Risk Tier</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#f0f0f0]">
                    {batchResult.results.map((r) => (
                      <tr key={r.row_index}>
                        <td className="tabular-nums px-4 py-2 font-medium text-[#1d1d1f]">
                          Patient #{r.row_index}
                        </td>
                        <td className="px-4 py-2 text-[#333333]">{r.label}</td>
                        <td className="tabular-nums px-4 py-2 text-right font-semibold text-[#1d1d1f]">
                          {(r.consensus_probability * 100).toFixed(1)}%
                        </td>
                        <td className="px-4 py-2 text-right">
                          <span
                            className={`inline-block rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ${riskBadgeStyle(
                              r.risk_tier
                            )}`}
                          >
                            {r.risk_tier}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="rounded-[12px] bg-[#f5f5f7] p-10 text-center text-sm text-[#7a7a7a]">
              Download the sample CSV template to see the required columns, then upload your
              patient file to screen the entire cohort at once.
            </div>
          )}
        </section>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <form
            onSubmit={handleSubmit}
            className="glass-card space-y-5 rounded-[18px] p-6 lg:col-span-7"
          >
            <div className="flex flex-col gap-3 border-b border-[#f0f0f0] pb-4 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="text-[20px] font-semibold tracking-[-0.2px] text-[#1d1d1f]">
                  3. Adjust Key Features
                </h2>
                <p className="mt-0.5 text-xs text-[#7a7a7a]">
                  Click <strong>?</strong> on any label to see what a term means.
                </p>
              </div>
              <div className="no-print flex items-center gap-2">
                <select
                  id="algorithm-select"
                  aria-label="Model selection"
                  value={algorithm}
                  onChange={(e) => setAlgorithm(e.target.value)}
                  className="rounded-full border border-[#d2d2d7] bg-[#fafafc] px-3 py-1.5 text-xs font-medium text-[#1d1d1f] focus:border-[#0071e3] focus:outline-none"
                >
                  {ALGORITHM_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {opt.label}
                    </option>
                  ))}
                </select>
                <button
                  type="submit"
                  disabled={submitting}
                  className="rounded-full bg-[#0066cc] px-4 py-1.5 text-xs font-medium text-white transition-colors hover:bg-[#0071e3] disabled:opacity-60"
                >
                  {submitting ? 'Predicting...' : 'Predict'}
                </button>
              </div>
            </div>

            {popover ? (
              <div className="no-print rounded-[12px] border border-[#0066cc]/30 bg-[#0066cc]/5 p-3.5 text-xs">
                <div className="flex items-start justify-between gap-2">
                  <strong className="text-[#1d1d1f]">{popover.term}</strong>
                  <button
                    type="button"
                    onClick={() => setPopover(null)}
                    className="text-[#7a7a7a] hover:text-[#1d1d1f]"
                  >
                    Close
                  </button>
                </div>
                {popover.loading ? (
                  <p className="mt-1 text-[#7a7a7a]">Looking up definition &amp; visual...</p>
                ) : popover.error ? (
                  <p className="mt-1 text-[#d70015]">{popover.error}</p>
                ) : (
                  <div className="mt-2 flex items-start gap-3">
                    <div className="flex-1">
                      <p className="leading-relaxed text-[#333333]">
                        {popover.data.extract}
                      </p>
                      {onOpenGlossary ? (
                        <button
                          type="button"
                          onClick={() => onOpenGlossary(popover.term)}
                          className="mt-2 font-medium text-[#0066cc] hover:underline"
                        >
                          Open Visual &amp; Animation Guide &rarr;
                        </button>
                      ) : null}
                    </div>
                    {popover.data.media?.[0]?.url ? (
                      <img
                        src={popover.data.media[0].url}
                        alt={popover.term}
                        className="h-20 w-20 shrink-0 rounded-[10px] border border-[#e0e0e0] bg-white object-contain p-1"
                      />
                    ) : null}
                  </div>
                )}
              </div>
            ) : null}

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {coreSpecs.map((spec) => (
                <FeatureControl
                  key={spec.name}
                  spec={spec}
                  value={formValues[spec.name]}
                  onChange={handleInputChange}
                  onQuickDefine={handleQuickDefine}
                />
              ))}
            </div>

            {advancedSpecs.length > 0 ? (
              <div className="border-t border-[#f0f0f0] pt-3">
                <button
                  type="button"
                  onClick={() => setShowAdvanced((prev) => !prev)}
                  className="no-print flex w-full items-center justify-between rounded-[11px] bg-[#f5f5f7] px-4 py-2.5 text-left text-xs font-medium text-[#1d1d1f] transition-colors hover:bg-[#ececf0]"
                >
                  <span>
                    Advanced &amp; Lab Measurements ({advancedSpecs.length} pre-filled)
                  </span>
                  <span className="text-[#0066cc]">
                    {showAdvanced ? 'Hide' : 'Show & Edit'}
                  </span>
                </button>

                {showAdvanced ? (
                  <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
                    {advancedSpecs.map((spec) => (
                      <FeatureControl
                        key={spec.name}
                        spec={spec}
                        value={formValues[spec.name]}
                        onChange={handleInputChange}
                        onQuickDefine={handleQuickDefine}
                      />
                    ))}
                  </div>
                ) : null}
              </div>
            ) : null}

            {error ? (
              <div className="rounded-[11px] bg-[#ff3b30]/10 px-4 py-3 text-sm text-[#d70015]">
                {error}
              </div>
            ) : null}
          </form>

          <aside className="space-y-4 lg:col-span-5">
            <div className="glass-card rounded-[18px] p-6">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-[20px] font-semibold tracking-[-0.2px] text-[#1d1d1f]">
                  Prediction Output
                </h2>
                {result ? (
                  <button
                    type="button"
                    onClick={() => window.print()}
                    className="no-print rounded-full bg-[#f5f5f7] px-3 py-1 text-xs font-medium text-[#0066cc] hover:bg-[#0066cc] hover:text-white"
                  >
                    Print / Save PDF
                  </button>
                ) : null}
              </div>

              {!result ? (
                <div className="mt-4 rounded-[12px] bg-[#f5f5f7] p-8 text-center">
                  <p className="text-sm text-[#333333]">
                    Click a <span className="font-semibold text-[#1d1d1f]">Quick-Fill</span>{' '}
                    sample above or adjust sliders and click{' '}
                    <span className="font-semibold text-[#0066cc]">Predict</span>.
                  </p>
                </div>
              ) : (
                <div className="mt-4 space-y-5">
                  <div className="rounded-[14px] bg-[#f5f5f7] p-5">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <p className="text-xs font-medium uppercase tracking-wider text-[#7a7a7a]">
                          {result.consensus.total_models > 1
                            ? '4-Model Consensus Probability'
                            : 'Predicted Risk Probability'}
                        </p>
                        <p className="tabular-nums mt-1 text-[40px] font-semibold leading-[1.1] tracking-tight text-[#1d1d1f]">
                          {(result.consensus.probability * 100).toFixed(1)}%
                        </p>
                      </div>
                      <span
                        className={`rounded-full px-3 py-1 text-xs font-semibold uppercase ${riskBadgeStyle(
                          result.consensus.risk_tier
                        )}`}
                      >
                        {result.consensus.risk_tier} risk
                      </span>
                    </div>

                    <div className="mt-4 h-2 w-full overflow-hidden rounded-full bg-[#e0e0e0]">
                      <div
                        className={`h-full transition-all ${barColor(result.consensus.risk_tier)}`}
                        style={{ width: `${Math.round(result.consensus.probability * 100)}%` }}
                      />
                    </div>

                    <div className="mt-3 flex items-center justify-between text-xs text-[#333333]">
                      <span className="font-semibold text-[#1d1d1f]">
                        {result.consensus.label}
                      </span>
                      <span className="tabular-nums text-[#7a7a7a]">
                        {result.consensus.positive_votes}/{result.consensus.total_models} models positive
                      </span>
                    </div>
                  </div>

                  <div>
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-[#7a7a7a]">
                      Model Breakdown
                    </h3>
                    <div className="mt-2 overflow-hidden rounded-[11px] border border-[#e0e0e0]">
                      <table className="w-full text-left text-sm">
                        <thead className="bg-[#fafafc] text-xs text-[#7a7a7a]">
                          <tr>
                            <th className="px-3.5 py-2.5 font-medium">Algorithm</th>
                            <th className="px-3.5 py-2.5 text-right font-medium">Probability</th>
                            <th className="px-3.5 py-2.5 text-right font-medium">Tier</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#f0f0f0]">
                          {result.predictions.map((p) => (
                            <tr key={p.algorithm}>
                              <td className="px-3.5 py-2.5 font-medium text-[#1d1d1f]">
                                {p.short_name}
                              </td>
                              <td className="tabular-nums px-3.5 py-2.5 text-right text-[#333333]">
                                {(p.probability * 100).toFixed(1)}%
                              </td>
                              <td className="px-3.5 py-2.5 text-right">
                                <span
                                  className={`inline-block rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ${riskBadgeStyle(
                                    p.risk_tier
                                  )}`}
                                >
                                  {p.risk_tier}
                                </span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {counterfactual && counterfactual.suggestions.length > 0 ? (
                    <div className="rounded-[14px] border border-[#34c759]/35 bg-[#34c759]/8 p-4">
                      <div className="flex items-center justify-between gap-2">
                        <div>
                          <h3 className="text-xs font-semibold uppercase tracking-wider text-[#1b7a34]">
                            How to Lower Risk
                          </h3>
                          <p className="mt-0.5 text-xs text-[#333333]">
                            Adjusting modifiable vitals drops consensus risk to{' '}
                            <strong className="tabular-nums text-[#1b7a34]">
                              {(counterfactual.combined_probability * 100).toFixed(1)}%
                            </strong>
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            setActivePreset('custom')
                            setFormValues(counterfactual.combined_features)
                            executePrediction(counterfactual.combined_features, 'improved')
                          }}
                          className="no-print shrink-0 rounded-full bg-[#1b7a34] px-3 py-1 text-[11px] font-medium text-white hover:bg-[#156329]"
                        >
                          Apply &amp; Preview
                        </button>
                      </div>
                      <ul className="mt-2.5 space-y-1 text-xs text-[#1d1d1f]">
                        {counterfactual.suggestions.map((s) => (
                          <li key={s.feature} className="flex items-center justify-between gap-2">
                            <span>
                              {s.label}: <span className="tabular-nums text-[#7a7a7a]">{s.current_value}</span> &rarr;{' '}
                              <strong className="tabular-nums text-[#1b7a34]">
                                {s.target_value} {s.unit}
                              </strong>
                            </span>
                            <span className="tabular-nums font-medium text-[#1b7a34]">
                              -{(s.risk_reduction * 100).toFixed(1)}%
                            </span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  ) : null}

                  {result.feature_contributions && result.feature_contributions.length > 0 ? (
                    <div>
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-[#7a7a7a]">
                        Why This Score? (Per-Patient Impact)
                      </h3>
                      <div className="mt-2 h-[180px] w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart
                            data={result.feature_contributions.map((c) => ({
                              label: c.label.split(' (')[0],
                              impactPct: Number((c.impact * 100).toFixed(1)),
                            }))}
                            layout="vertical"
                            margin={{ top: 4, right: 14, left: 16, bottom: 0 }}
                          >
                            <CartesianGrid stroke="#f0f0f0" strokeDasharray="3 3" />
                            <XAxis type="number" tickFormatter={(v) => `${v > 0 ? '+' : ''}${v}%`} tick={{ fontSize: 10, fill: '#7a7a7a' }} tickLine={false} />
                            <YAxis type="category" dataKey="label" width={105} tick={{ fontSize: 10, fill: '#333333' }} tickLine={false} />
                            <ReferenceLine x={0} stroke="#1d1d1f" />
                            <Tooltip formatter={(v) => [`${v > 0 ? '+' : ''}${v}%`, 'Risk Impact']} contentStyle={{ borderRadius: '10px', fontSize: '11px' }} />
                            <Bar isAnimationActive={false} dataKey="impactPct" radius={[4, 4, 4, 4]}>
                              {result.feature_contributions.map((c) => (
                                <Cell key={c.name} fill={c.impact >= 0 ? '#ea2261' : '#0066cc'} />
                              ))}
                            </Bar>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  ) : null}

                  <div>
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-[#7a7a7a]">
                      Notable Feature Deviations (vs. Training Median)
                    </h3>
                    <div className="mt-2 space-y-1.5">
                      {result.notable_features.map((feat) => (
                        <div
                          key={feat.name}
                          className="flex items-center justify-between rounded-[11px] bg-[#fafafc] px-3.5 py-2 text-xs"
                        >
                          <span className="font-medium text-[#1d1d1f]">{feat.label}</span>
                          <span className="tabular-nums text-[#7a7a7a]">
                            {feat.value} {feat.unit} (med {feat.training_median}, z=
                            {feat.z_score > 0 ? `+${feat.z_score}` : feat.z_score})
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              <p className="mt-5 border-t border-[#f0f0f0] pt-3.5 text-[11px] leading-relaxed text-[#7a7a7a]">
                Research &amp; educational prototype trained on UCI ML datasets. Predictions are
                statistical estimates and not a substitute for clinical diagnosis.
              </p>
            </div>

            {radarData.length >= 3 ? (
              <div className="no-print glass-card rounded-[18px] p-5">
                <h3 className="text-sm font-semibold text-[#1d1d1f]">
                  Patient Vitals Radar Profile
                </h3>
                <p className="text-[11px] text-[#7a7a7a]">
                  Compares your current inputs against Healthy and High-Risk baselines (normalized %).
                </p>
                <div className="mt-2 h-[220px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <RadarChart data={radarData}>
                      <PolarGrid stroke="#e0e0e0" />
                      <PolarAngleAxis dataKey="metric" tick={{ fontSize: 10, fill: '#333333' }} />
                      <Radar isAnimationActive={false} name="Healthy" dataKey="Healthy" stroke="#34c759" fill="#34c759" fillOpacity={0.12} />
                      <Radar isAnimationActive={false} name="High-Risk" dataKey="HighRisk" stroke="#ea2261" fill="#ea2261" fillOpacity={0.12} />
                      <Radar isAnimationActive={false} name="Patient" dataKey="Patient" stroke="#0066cc" fill="#0066cc" fillOpacity={0.28} strokeWidth={2} />
                      <Legend wrapperStyle={{ fontSize: '10px' }} />
                    </RadarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            ) : null}
          </aside>
        </div>
      )}

      {history.length >= 2 ? (
        <section className="no-print glass-card rounded-[18px] p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-[18px] font-semibold text-[#1d1d1f]">
                Recent Scenarios — Compare Patient A vs. B
              </h2>
              <p className="text-xs text-[#7a7a7a]">
                Saved locally in your browser so you can compare two runs side by side.
              </p>
            </div>
            <button
              type="button"
              onClick={handleClearHistory}
              className="rounded-full bg-[#f5f5f7] px-3 py-1 text-xs font-medium text-[#7a7a7a] hover:text-[#d70015]"
            >
              Clear History
            </button>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
            {[
              { label: 'Scenario A', idx: compareA, setIdx: setCompareA, item: scenarioA },
              { label: 'Scenario B', idx: compareB, setIdx: setCompareB, item: scenarioB },
            ].map((slot) => (
              <div key={slot.label} className="rounded-[12px] bg-[#fafafc] p-4 ring-1 ring-[#e0e0e0]/70">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wider text-[#7a7a7a]">
                    {slot.label}
                  </span>
                  <select
                    value={slot.idx}
                    onChange={(e) => slot.setIdx(Number(e.target.value))}
                    className="rounded-full border border-[#d2d2d7] bg-white px-2.5 py-1 text-xs text-[#1d1d1f]"
                  >
                    {history.map((h, i) => (
                      <option key={h.id} value={i}>
                        #{i + 1} · {h.diseaseName} ({h.tag}) — {(h.probability * 100).toFixed(1)}% ({h.timestamp})
                      </option>
                    ))}
                  </select>
                </div>
                {slot.item ? (
                  <div className="mt-3 flex items-center justify-between">
                    <div>
                      <p className="text-sm font-semibold text-[#1d1d1f]">{slot.item.diseaseName}</p>
                      <p className="text-xs text-[#7a7a7a]">
                        Profile: {slot.item.tag} · {slot.item.positiveVotes}/{slot.item.totalModels} models positive
                      </p>
                    </div>
                    <div className="text-right">
                      <p className="tabular-nums text-2xl font-semibold text-[#1d1d1f]">
                        {(slot.item.probability * 100).toFixed(1)}%
                      </p>
                      <span
                        className={`inline-block rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${riskBadgeStyle(
                          slot.item.riskTier
                        )}`}
                      >
                        {slot.item.riskTier}
                      </span>
                    </div>
                  </div>
                ) : null}
              </div>
            ))}
          </div>
        </section>
      ) : null}
    </div>
  )
}
