import { memo, useEffect, useMemo, useRef, useState } from 'react'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import { fetchAnalytics, fetchBenchmarks, fetchSensitivity } from '../api/client'

const SERIES = [
  { key: 'consensus', label: 'Consensus', color: '#1d1d1f', width: 3 },
  { key: 'xgboost', label: 'XGBoost', color: '#ea2261', width: 2 },
  { key: 'random_forest', label: 'Random Forest', color: '#34c759', width: 2 },
  { key: 'logistic_regression', label: 'LogReg', color: '#0066cc', width: 2 },
  { key: 'svm', label: 'SVM', color: '#5856d6', width: 2 },
]

const CHART_CARDS = [
  {
    key: 'kde_drivers',
    title: 'Feature Overlap vs. Separation (Density Curves)',
    insight:
      'Where blue (Healthy) and pink (Disease Risk) overlap is where borderline patients sit—and where models make false positives or false negatives.',
  },
  {
    key: 'box_swarm',
    title: 'Median, IQR & Patient Outliers (Box + Strip Plot)',
    insight:
      'Shows the middle 50% range (box), median line, and individual patient dots so you can spot extreme clinical outliers.',
  },
  {
    key: 'violin_split',
    title: 'Full Distribution Shape & Quartiles (Violin Plot)',
    insight:
      'Wider sections show where most patients cluster, with dashed quartile lines comparing Healthy vs. Disease Risk.',
  },
  {
    key: '2d_contour',
    title: '2D Risk Density Contours (Top 2 Drivers)',
    insight:
      'Non-linear contour zones show how the top two clinical features interact together.',
  },
  {
    key: 'correlation_heatmap',
    title: 'Feature & Risk Correlation Matrix',
    insight:
      'Dark red highlights strong positive risk drivers; dark blue shows protective factors.',
  },
  {
    key: 'roc_pr_curves',
    title: 'ROC & Precision-Recall Curves (4-Model Comparison)',
    insight:
      'Curves hugging top-left (ROC) and top-right (PR) catch more true cases with fewer false alarms.',
  },
]

function LazyChartSection({ children, minHeight = 220 }) {
  const ref = useRef(null)
  const [visible, setVisible] = useState(false)

  useEffect(() => {
    if (visible) return
    const el = ref.current
    if (!el || typeof IntersectionObserver === 'undefined') {
      setVisible(true)
      return
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries[0]?.isIntersecting) {
          setVisible(true)
          observer.disconnect()
        }
      },
      { rootMargin: '180px' }
    )
    observer.observe(el)
    return () => observer.disconnect()
  }, [visible])

  return (
    <div ref={ref} style={{ minHeight }}>
      {visible ? children : null}
    </div>
  )
}

const StaticScoreBarCard = memo(function StaticScoreBarCard({ barData }) {
  return (
    <section className="glass-card rounded-[18px] p-6 lg:col-span-5">
      <h2 className="text-[18px] font-semibold tracking-[-0.2px] text-[#1d1d1f]">
        Model Score Comparison
      </h2>
      <p className="text-xs text-[#7a7a7a]">
        Grouped comparison of Accuracy, F1, and ROC-AUC (%).
      </p>
      <div className="mt-4 h-[310px] w-full">
        {barData.length > 0 ? (
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={barData}
              margin={{ top: 10, right: 8, left: -14, bottom: 4 }}
            >
              <CartesianGrid stroke="#f0f0f0" strokeDasharray="3 3" />
              <XAxis
                dataKey="name"
                tick={{ fontSize: 11, fill: '#333333' }}
                tickLine={false}
              />
              <YAxis
                domain={[50, 100]}
                tickFormatter={(v) => `${v}%`}
                tick={{ fontSize: 11, fill: '#7a7a7a' }}
                tickLine={false}
              />
              <Tooltip
                formatter={(val) => [`${val}%`]}
                contentStyle={{
                  borderRadius: '11px',
                  border: '1px solid #e0e0e0',
                  fontSize: '12px',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '11px' }} />
              <Bar isAnimationActive={false} dataKey="Accuracy" fill="#5856d6" radius={[5, 5, 0, 0]} />
              <Bar isAnimationActive={false} dataKey="F1" fill="#34c759" radius={[5, 5, 0, 0]} />
              <Bar isAnimationActive={false} dataKey="ROC-AUC" fill="#0066cc" radius={[5, 5, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        ) : (
          <div className="rounded-[12px] bg-[#f5f5f7] p-10 text-center text-xs text-[#7a7a7a]">
            Loading model scores...
          </div>
        )}
      </div>
    </section>
  )
})

export default function VisualTrends({ diseases }) {
  const [selectedDiseaseId, setSelectedDiseaseId] = useState(diseases[0]?.id || 'heart')
  const disease = diseases.find((d) => d.id === selectedDiseaseId) || diseases[0]

  const [selectedFeature, setSelectedFeature] = useState(
    () => diseases[0]?.feature_specs?.[0]?.name || 'age'
  )
  const [yFeature, setYFeature] = useState(
    () => diseases[0]?.feature_specs?.[3]?.name || diseases[0]?.feature_specs?.[1]?.name || 'age'
  )
  const [basePreset, setBasePreset] = useState('normal')
  const [sensitivity, setSensitivity] = useState(null)
  const [sensitivityError, setSensitivityError] = useState(null)
  const [analytics, setAnalytics] = useState(null)
  const [reloadTick, setReloadTick] = useState(0)
  const [benchmark, setBenchmark] = useState(null)
  const [activeIdx, setActiveIdx] = useState(8)
  const [expandedChart, setExpandedChart] = useState(null)

  function handleSelectDisease(nextId) {
    const nextDisease = diseases.find((d) => d.id === nextId)
    setSelectedDiseaseId(nextId)
    setSelectedFeature(nextDisease?.feature_specs?.[0]?.name || 'age')
    setYFeature(
      nextDisease?.feature_specs?.[3]?.name || nextDisease?.feature_specs?.[1]?.name || 'age'
    )
    setSensitivity(null)
    setSensitivityError(null)
    setAnalytics(null)
    setBenchmark(null)
  }

  useEffect(() => {
    if (!disease) return
    let active = true
    fetchBenchmarks(disease.id)
      .then((b) => {
        if (active) setBenchmark(b)
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [disease])

  useEffect(() => {
    if (!disease) return
    let active = true
    fetchAnalytics({
      disease: disease.id,
      feature: selectedFeature,
      yFeature,
    })
      .then((data) => {
        if (active) setAnalytics(data)
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [disease, selectedFeature, yFeature, reloadTick])

  useEffect(() => {
    if (!disease) return
    let active = true
    const base = disease.presets[basePreset] || disease.presets.normal
    fetchSensitivity({
      disease: disease.id,
      feature: selectedFeature,
      base_features: base,
      steps: 17,
    })
      .then((data) => {
        if (!active) return
        setSensitivity(data)
        setSensitivityError(null)
        setActiveIdx(Math.floor((data.points.length - 1) / 2))
      })
      .catch((err) => {
        if (!active) return
        setSensitivity(null)
        setSensitivityError(err.message || 'Failed to load sensitivity curve.')
      })
    return () => {
      active = false
    }
  }, [disease, selectedFeature, basePreset, reloadTick])

  useEffect(() => {
    if (!expandedChart) return
    function onKeyDown(e) {
      if (e.key === 'Escape') setExpandedChart(null)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [expandedChart])

  const lineData = useMemo(() => {
    if (!sensitivity?.points) return []
    return sensitivity.points.map((pt) => {
      const vals = [pt.svm, pt.logistic_regression, pt.random_forest, pt.xgboost].map((v) =>
        Number((v * 100).toFixed(1))
      )
      return {
        value: pt.value,
        consensus: Number((pt.consensus * 100).toFixed(1)),
        xgboost: Number((pt.xgboost * 100).toFixed(1)),
        random_forest: Number((pt.random_forest * 100).toFixed(1)),
        logistic_regression: Number((pt.logistic_regression * 100).toFixed(1)),
        svm: Number((pt.svm * 100).toFixed(1)),
        minRisk: Math.min(...vals),
        maxRisk: Math.max(...vals),
      }
    })
  }, [sensitivity])

  const barData = useMemo(() => {
    if (!benchmark?.models) return []
    return Object.values(benchmark.models).map((m) => ({
      name: m.short_name,
      Accuracy: Number((m.accuracy * 100).toFixed(1)),
      F1: Number((m.f1 * 100).toFixed(1)),
      'ROC-AUC': Number((m.roc_auc * 100).toFixed(1)),
    }))
  }, [benchmark])

  const confusionBarData = useMemo(() => {
    if (!benchmark?.models) return []
    return Object.values(benchmark.models).map((m) => ({
      name: m.short_name,
      'True Positive': m.confusion_matrix[1][1],
      'True Negative': m.confusion_matrix[0][0],
      'False Positive': m.confusion_matrix[0][1],
      'False Negative': m.confusion_matrix[1][0],
    }))
  }, [benchmark])

  const cvVsTestBarData = useMemo(() => {
    if (!benchmark?.models) return []
    return Object.values(benchmark.models).map((m) => ({
      name: m.short_name,
      '5-Fold CV AUC': Number((m.cv_roc_auc_mean * 100).toFixed(1)),
      'Held-Out Test AUC': Number((m.roc_auc * 100).toFixed(1)),
    }))
  }, [benchmark])

  const activePoint =
    lineData[Math.min(activeIdx, Math.max(0, lineData.length - 1))]

  return (
    <div className="space-y-6">
      <section className="glass-card flex flex-wrap items-center justify-between gap-3 rounded-[18px] p-5">
        <div className="flex flex-wrap gap-2">
          {diseases.map((d) => {
            const active = d.id === selectedDiseaseId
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
        <span className="text-xs text-[#7a7a7a]">
          Live Risk Explorer · Interactive Distributions · Click Any Diagnostic Plot to Zoom
        </span>
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="glass-card rounded-[18px] p-6 lg:col-span-7">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-[18px] font-semibold tracking-[-0.2px] text-[#1d1d1f]">
                Interactive &ldquo;What-If&rdquo; Risk Curve
              </h2>
              <p className="text-xs text-[#7a7a7a]">
                Hover the chart or drag the slider to shift the patient&apos;s value live.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <select
                aria-label="Feature to sweep"
                value={selectedFeature}
                onChange={(e) => setSelectedFeature(e.target.value)}
                className="rounded-full border border-[#d2d2d7] bg-[#fafafc] px-3 py-1.5 text-xs font-medium text-[#1d1d1f] focus:border-[#0071e3] focus:outline-none"
              >
                {disease.feature_specs.map((spec) => (
                  <option key={spec.name} value={spec.name}>
                    {spec.label}
                  </option>
                ))}
              </select>
              <select
                aria-label="Base patient profile"
                value={basePreset}
                onChange={(e) => setBasePreset(e.target.value)}
                className="rounded-full border border-[#d2d2d7] bg-[#fafafc] px-3 py-1.5 text-xs font-medium text-[#1d1d1f] focus:border-[#0071e3] focus:outline-none"
              >
                <option value="normal">Base: Healthy</option>
                <option value="high_risk">Base: High-Risk</option>
              </select>
            </div>
          </div>

          <div className="mt-4">
            {sensitivityError ? (
              <div className="rounded-[12px] bg-[#ff3b30]/10 p-5 text-xs text-[#1d1d1f]">
                <p className="font-semibold text-[#d70015]">
                  Live sensitivity endpoint not reachable ({sensitivityError})
                </p>
                <p className="mt-1 text-[#333333]">
                  Restart your backend server so it loads the{' '}
                  <code className="rounded bg-white px-1.5 py-0.5">/api/v1/sensitivity</code>{' '}
                  route.
                </p>
                <button
                  type="button"
                  onClick={() => {
                    setSensitivityError(null)
                    setReloadTick((t) => t + 1)
                  }}
                  className="mt-3 rounded-full bg-[#0066cc] px-4 py-1.5 text-xs font-medium text-white hover:bg-[#0071e3]"
                >
                  Retry Connection
                </button>
              </div>
            ) : lineData.length > 0 ? (
              <>
                <div className="h-[270px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={lineData}
                      margin={{ top: 10, right: 16, left: -12, bottom: 4 }}
                      onMouseMove={(state) => {
                        if (typeof state?.activeTooltipIndex === 'number') {
                          setActiveIdx(state.activeTooltipIndex)
                        }
                      }}
                    >
                      <CartesianGrid stroke="#f0f0f0" strokeDasharray="3 3" />
                      <XAxis
                        dataKey="value"
                        tick={{ fontSize: 11, fill: '#7a7a7a' }}
                        tickLine={false}
                      />
                      <YAxis
                        domain={[0, 100]}
                        tickFormatter={(v) => `${v}%`}
                        tick={{ fontSize: 11, fill: '#7a7a7a' }}
                        tickLine={false}
                      />
                      <Tooltip
                        formatter={(val, name) => [`${val}%`, name]}
                        labelFormatter={(label) =>
                          `${sensitivity.label}: ${label}${sensitivity.unit ? ` ${sensitivity.unit}` : ''}`
                        }
                        contentStyle={{
                          borderRadius: '11px',
                          border: '1px solid #e0e0e0',
                          fontSize: '12px',
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: '11px' }} />
                      {activePoint ? (
                        <ReferenceLine
                          x={activePoint.value}
                          stroke="#1d1d1f"
                          strokeDasharray="3 3"
                        />
                      ) : null}
                      {SERIES.map((s) => (
                        <Line
                          key={s.key}
                          type="monotone"
                          dataKey={s.key}
                          name={s.label}
                          stroke={s.color}
                          strokeWidth={s.width}
                          dot={false}
                          isAnimationActive={false}
                          activeDot={{ r: 5 }}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>

                <div className="mt-3 flex flex-col gap-3 rounded-[12px] bg-[#f5f5f7] p-3.5 sm:flex-row sm:items-center sm:justify-between">
                  <div className="flex flex-1 items-center gap-3">
                    <span className="text-xs font-medium text-[#1d1d1f]">
                      Shift {sensitivity.label}:
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={lineData.length - 1}
                      value={activeIdx}
                      onChange={(e) => setActiveIdx(Number(e.target.value))}
                      className="h-1.5 flex-1 cursor-pointer accent-[#0066cc]"
                    />
                    <span className="tabular-nums text-xs font-semibold text-[#0066cc]">
                      {activePoint?.value} {sensitivity.unit}
                    </span>
                  </div>
                  <div className="tabular-nums text-xs font-semibold text-[#1d1d1f]">
                    Consensus Risk: {activePoint?.consensus ?? 0}%
                  </div>
                </div>
              </>
            ) : (
              <div className="rounded-[12px] bg-[#f5f5f7] p-10 text-center text-xs text-[#7a7a7a]">
                Computing live sensitivity curve...
              </div>
            )}
          </div>
        </section>

        <StaticScoreBarCard barData={barData} />
      </div>

      {/* Interactive Single-Focus Statistical Explorer (Lazy-Mounted for Smooth 60fps) */}
      <LazyChartSection minHeight={310}>
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section className="glass-card rounded-[18px] p-5">
          <h2 className="text-[16px] font-semibold text-[#1d1d1f]">
            Interactive Density: {analytics?.feature_label || 'Feature'}
          </h2>
          <p className="mt-0.5 text-xs text-[#7a7a7a]">
            Crystal-clear single-feature overlap between Healthy and Disease Risk patients.
          </p>
          <div className="mt-3 h-[210px] w-full">
            {analytics?.kde_series ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={analytics.kde_series} margin={{ top: 8, right: 8, left: -24, bottom: 0 }}>
                  <CartesianGrid stroke="#f0f0f0" strokeDasharray="3 3" />
                  <XAxis dataKey="x" tick={{ fontSize: 10, fill: '#7a7a7a' }} tickLine={false} />
                  <YAxis tick={{ fontSize: 10, fill: '#7a7a7a' }} tickLine={false} />
                  <Tooltip contentStyle={{ borderRadius: '10px', fontSize: '11px' }} />
                  <Legend wrapperStyle={{ fontSize: '10px' }} />
                  <Area isAnimationActive={false} type="monotone" dataKey="healthy" name="Healthy" stroke="#0066cc" fill="#0066cc" fillOpacity={0.22} />
                  <Area isAnimationActive={false} type="monotone" dataKey="risk" name="Disease Risk" stroke="#ea2261" fill="#ea2261" fillOpacity={0.22} />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="rounded-[12px] bg-[#f5f5f7] p-8 text-center text-xs text-[#7a7a7a]">
                Restart backend for live distribution...
              </div>
            )}
          </div>
          {analytics?.summary_stats ? (
            <div className="mt-2 grid grid-cols-2 gap-2 text-[11px]">
              <div className="rounded-[9px] bg-[#0066cc]/8 px-2.5 py-1.5 text-[#1d1d1f]">
                <span className="font-semibold text-[#0066cc]">Healthy</span> · Med{' '}
                <span className="tabular-nums font-medium">{analytics.summary_stats.healthy.median}</span>{' '}
                (IQR {analytics.summary_stats.healthy.q1}–{analytics.summary_stats.healthy.q3})
              </div>
              <div className="rounded-[9px] bg-[#ea2261]/8 px-2.5 py-1.5 text-[#1d1d1f]">
                <span className="font-semibold text-[#ea2261]">At-Risk</span> · Med{' '}
                <span className="tabular-nums font-medium">{analytics.summary_stats.risk.median}</span>{' '}
                (IQR {analytics.summary_stats.risk.q1}–{analytics.summary_stats.risk.q3})
              </div>
            </div>
          ) : null}
        </section>

        <section className="glass-card rounded-[18px] p-5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-[16px] font-semibold text-[#1d1d1f]">
              Interactive 2D Patient Scatter
            </h2>
            <select
              aria-label="Y-axis feature"
              value={yFeature}
              onChange={(e) => setYFeature(e.target.value)}
              className="rounded-full border border-[#d2d2d7] bg-[#fafafc] px-2.5 py-1 text-[11px] font-medium text-[#1d1d1f] focus:outline-none"
            >
              {disease.feature_specs.map((spec) => (
                <option key={spec.name} value={spec.name}>
                  Y: {spec.label}
                </option>
              ))}
            </select>
          </div>
          <p className="mt-0.5 text-xs text-[#7a7a7a]">
            Hover any patient dot to inspect exact {analytics?.feature_label || 'X'} vs.{' '}
            {analytics?.y_feature_label || 'Y'} values.
          </p>
          <div className="mt-3 h-[240px] w-full">
            {analytics?.scatter ? (
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                  <CartesianGrid stroke="#f0f0f0" strokeDasharray="3 3" />
                  <XAxis type="number" dataKey="x" name={analytics.feature_label} tick={{ fontSize: 10, fill: '#7a7a7a' }} tickLine={false} />
                  <YAxis type="number" dataKey="y" name={analytics.y_feature_label} tick={{ fontSize: 10, fill: '#7a7a7a' }} tickLine={false} />
                  <ZAxis range={[36, 36]} />
                  <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={{ borderRadius: '10px', fontSize: '11px' }} />
                  <Legend wrapperStyle={{ fontSize: '10px' }} />
                  <Scatter isAnimationActive={false} name="Healthy" data={analytics.scatter.healthy} fill="#0066cc" fillOpacity={0.65} />
                  <Scatter isAnimationActive={false} name="Disease Risk" data={analytics.scatter.risk} fill="#ea2261" fillOpacity={0.65} />
                </ScatterChart>
              </ResponsiveContainer>
            ) : (
              <div className="rounded-[12px] bg-[#f5f5f7] p-8 text-center text-xs text-[#7a7a7a]">
                Restart backend for live scatter...
              </div>
            )}
          </div>
        </section>

        <section className="glass-card rounded-[18px] p-5">
          <h2 className="text-[16px] font-semibold text-[#1d1d1f]">
            Top Clinical Risk Drivers (Correlation)
          </h2>
          <p className="mt-0.5 text-xs text-[#7a7a7a]">
            Pink bars increase risk; blue bars are protective indicators.
          </p>
          <div className="mt-3 h-[240px] w-full">
            {analytics?.correlations ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={analytics.correlations}
                  layout="vertical"
                  margin={{ top: 4, right: 14, left: 20, bottom: 0 }}
                >
                  <CartesianGrid stroke="#f0f0f0" strokeDasharray="3 3" />
                  <XAxis type="number" domain={[-1, 1]} tick={{ fontSize: 10, fill: '#7a7a7a' }} tickLine={false} />
                  <YAxis type="category" dataKey="label" width={110} tick={{ fontSize: 10, fill: '#333333' }} tickLine={false} />
                  <ReferenceLine x={0} stroke="#1d1d1f" />
                  <Tooltip contentStyle={{ borderRadius: '10px', fontSize: '11px' }} />
                  <Bar isAnimationActive={false} dataKey="correlation" name="Correlation (r)" radius={[4, 4, 4, 4]}>
                    {analytics.correlations.map((entry) => (
                      <Cell
                        key={entry.name}
                        fill={entry.correlation >= 0 ? '#ea2261' : '#0066cc'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="rounded-[12px] bg-[#f5f5f7] p-8 text-center text-xs text-[#7a7a7a]">
                Restart backend for correlation chart...
              </div>
            )}
          </div>
        </section>
      </div>
      </LazyChartSection>

      <LazyChartSection minHeight={260}>
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section className="glass-card rounded-[18px] p-5">
          <h2 className="text-[16px] font-semibold text-[#1d1d1f]">
            Model Agreement &amp; Spread (Area)
          </h2>
          <p className="mt-0.5 text-xs text-[#7a7a7a]">
            Upper vs. lower risk bounds across all 4 models as {sensitivity?.label || 'feature'} changes.
          </p>
          <div className="mt-3 h-[220px] w-full">
            {lineData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={lineData} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                  <CartesianGrid stroke="#f0f0f0" strokeDasharray="3 3" />
                  <XAxis dataKey="value" tick={{ fontSize: 10, fill: '#7a7a7a' }} tickLine={false} />
                  <YAxis domain={[0, 100]} tickFormatter={(v) => `${v}%`} tick={{ fontSize: 10, fill: '#7a7a7a' }} tickLine={false} />
                  <Tooltip formatter={(v) => [`${v}%`]} contentStyle={{ borderRadius: '10px', fontSize: '11px' }} />
                  <Area type="monotone" dataKey="maxRisk" name="Highest Model" stroke="#ea2261" fill="#ea2261" fillOpacity={0.14} />
                  <Area type="monotone" dataKey="consensus" name="Consensus" stroke="#0066cc" fill="#0066cc" fillOpacity={0.18} />
                  <Area type="monotone" dataKey="minRisk" name="Lowest Model" stroke="#34c759" fill="#ffffff" fillOpacity={0.4} />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="rounded-[12px] bg-[#f5f5f7] p-8 text-center text-xs text-[#7a7a7a]">
                Waiting for sensitivity data...
              </div>
            )}
          </div>
        </section>

        <section className="glass-card rounded-[18px] p-5">
          <h2 className="text-[16px] font-semibold text-[#1d1d1f]">
            Correct vs. Error Breakdown (Test Set)
          </h2>
          <p className="mt-0.5 text-xs text-[#7a7a7a]">
            Exact True Positives, True Negatives, False Positives, and False Negatives.
          </p>
          <div className="mt-3 h-[220px] w-full">
            {confusionBarData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={confusionBarData} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                  <CartesianGrid stroke="#f0f0f0" strokeDasharray="3 3" />
                  <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#333333' }} tickLine={false} />
                  <YAxis tick={{ fontSize: 10, fill: '#7a7a7a' }} tickLine={false} />
                  <Tooltip contentStyle={{ borderRadius: '10px', fontSize: '11px' }} />
                  <Legend wrapperStyle={{ fontSize: '10px' }} />
                  <Bar dataKey="True Positive" stackId="a" fill="#34c759" />
                  <Bar dataKey="True Negative" stackId="a" fill="#0066cc" />
                  <Bar dataKey="False Positive" stackId="a" fill="#ff9500" />
                  <Bar dataKey="False Negative" stackId="a" fill="#ea2261" />
                </BarChart>
              </ResponsiveContainer>
            ) : null}
          </div>
        </section>

        <section className="glass-card rounded-[18px] p-5">
          <h2 className="text-[16px] font-semibold text-[#1d1d1f]">
            5-Fold CV vs. Test Stability
          </h2>
          <p className="mt-0.5 text-xs text-[#7a7a7a]">
            Checks whether models generalize consistently from training folds to unseen test patients.
          </p>
          <div className="mt-3 h-[220px] w-full">
            {cvVsTestBarData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={cvVsTestBarData} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                  <CartesianGrid stroke="#f0f0f0" strokeDasharray="3 3" />
                  <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#333333' }} tickLine={false} />
                  <YAxis domain={[60, 100]} tickFormatter={(v) => `${v}%`} tick={{ fontSize: 10, fill: '#7a7a7a' }} tickLine={false} />
                  <Tooltip formatter={(v) => [`${v}%`]} contentStyle={{ borderRadius: '10px', fontSize: '11px' }} />
                  <Legend wrapperStyle={{ fontSize: '10px' }} />
                  <Bar dataKey="5-Fold CV AUC" fill="#5856d6" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Held-Out Test AUC" fill="#0066cc" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : null}
          </div>
        </section>
      </div>
      </LazyChartSection>

      {/* Compact Diagnostic Plots with Click-to-Zoom Lightbox */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {CHART_CARDS.map((card) => {
          const src = `/charts/${disease.id}_${card.key}.png`
          return (
            <article
              key={card.key}
              className="glass-card overflow-hidden rounded-[18px] p-5"
            >
              <div className="flex items-start justify-between gap-2">
                <h2 className="text-[18px] font-semibold tracking-[-0.2px] text-[#1d1d1f]">
                  {card.title}
                </h2>
                <button
                  type="button"
                  onClick={() => setExpandedChart({ src, title: card.title, insight: card.insight })}
                  className="shrink-0 rounded-full bg-[#f5f5f7] px-3 py-1 text-[11px] font-medium text-[#0066cc] transition-colors hover:bg-[#0066cc] hover:text-white"
                >
                  Zoom Full View
                </button>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-[#7a7a7a]">
                {card.insight}
              </p>
              <button
                type="button"
                onClick={() => setExpandedChart({ src, title: card.title, insight: card.insight })}
                className="mt-4 block w-full cursor-zoom-in overflow-hidden rounded-[12px] border border-[#f0f0f0] bg-[#ffffff]"
              >
                <img
                  src={src}
                  alt={`${disease.name} — ${card.title}`}
                  className="h-auto w-full object-contain"
                  loading="lazy"
                />
              </button>
            </article>
          )
        })}
      </div>

      {expandedChart ? (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-md"
          onClick={() => setExpandedChart(null)}
        >
          <div
            className="glass-card max-h-[92vh] w-full max-w-5xl overflow-y-auto rounded-[20px] bg-white/95 p-6"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-4">
              <div>
                <h3 className="text-lg font-semibold text-[#1d1d1f]">
                  {expandedChart.title}
                </h3>
                <p className="mt-0.5 text-xs text-[#7a7a7a]">{expandedChart.insight}</p>
              </div>
              <button
                type="button"
                onClick={() => setExpandedChart(null)}
                className="rounded-full bg-[#1d1d1f] px-4 py-1.5 text-xs font-medium text-white hover:bg-[#333333]"
              >
                Close (Esc)
              </button>
            </div>
            <img
              src={expandedChart.src}
              alt={expandedChart.title}
              className="mt-4 h-auto w-full rounded-[12px] border border-[#e0e0e0] bg-white"
            />
          </div>
        </div>
      ) : null}
    </div>
  )
}
