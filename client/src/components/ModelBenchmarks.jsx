import { useEffect, useMemo, useState } from 'react'
import { fetchBenchmarks } from '../api/client'

function pct(val) {
  return `${(val * 100).toFixed(1)}%`
}

export default function ModelBenchmarks({ diseases }) {
  const [selectedDiseaseId, setSelectedDiseaseId] = useState(diseases[0]?.id || 'heart')
  const [benchmark, setBenchmark] = useState(null)
  const [selectedAlgo, setSelectedAlgo] = useState('xgboost')
  const [error, setError] = useState(null)

  const loading = !benchmark && !error

  function handleSelectDisease(nextId) {
    if (nextId === selectedDiseaseId) return
    setBenchmark(null)
    setError(null)
    setSelectedDiseaseId(nextId)
  }

  useEffect(() => {
    let active = true
    fetchBenchmarks(selectedDiseaseId)
      .then((data) => {
        if (!active) return
        setBenchmark(data)
        setSelectedAlgo(data.best_algorithm || 'xgboost')
      })
      .catch((err) => {
        if (active) setError(err.message || 'Failed to load benchmarks.')
      })
    return () => {
      active = false
    }
  }, [selectedDiseaseId])

  const modelRows = useMemo(() => {
    if (!benchmark?.models) return []
    return Object.values(benchmark.models)
  }, [benchmark])

  const activeModel = benchmark?.models?.[selectedAlgo] || modelRows[0]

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
          Stratified 80/20 Split · 5-Fold Cross-Validation
        </span>
      </section>

      {loading ? (
        <div className="rounded-[18px] bg-[#ffffff] p-10 text-center text-sm text-[#7a7a7a]">
          Loading benchmark metrics...
        </div>
      ) : error ? (
        <div className="rounded-[18px] bg-[#ffffff] p-5 text-sm text-[#d70015]">
          {error}
        </div>
      ) : benchmark ? (
        <>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="glass-card rounded-[18px] p-5">
              <p className="text-xs font-medium text-[#7a7a7a]">Total Samples</p>
              <p className="tabular-nums mt-1.5 text-[28px] font-semibold leading-none text-[#1d1d1f]">
                {benchmark.sample_count}
              </p>
              <p className="tabular-nums mt-2 text-xs text-[#7a7a7a]">
                {benchmark.train_count} train / {benchmark.test_count} test
              </p>
            </div>
            <div className="glass-card rounded-[18px] p-5">
              <p className="text-xs font-medium text-[#7a7a7a]">Clinical Features</p>
              <p className="tabular-nums mt-1.5 text-[28px] font-semibold leading-none text-[#1d1d1f]">
                {benchmark.feature_count}
              </p>
              <p className="mt-2 text-xs text-[#7a7a7a]">Validated clinical inputs</p>
            </div>
            <div className="glass-card rounded-[18px] p-5">
              <p className="text-xs font-medium text-[#7a7a7a]">Positive Class Rate</p>
              <p className="tabular-nums mt-1.5 text-[28px] font-semibold leading-none text-[#1d1d1f]">
                {pct(benchmark.positive_rate)}
              </p>
              <p className="mt-2 text-xs text-[#7a7a7a]">Stratified across splits</p>
            </div>
            <div className="glass-card rounded-[18px] p-5">
              <p className="text-xs font-medium text-[#7a7a7a]">Top Model (Test ROC-AUC)</p>
              <p className="mt-1.5 text-[22px] font-semibold leading-tight text-[#0066cc]">
                {benchmark.models[benchmark.best_algorithm]?.short_name}
              </p>
              <p className="tabular-nums mt-2 text-xs text-[#7a7a7a]">
                AUC {benchmark.models[benchmark.best_algorithm]?.roc_auc.toFixed(4)}
              </p>
            </div>
          </div>

          <section className="glass-card overflow-hidden rounded-[18px]">
            <div className="border-b border-[#f0f0f0] px-6 py-4">
              <h2 className="text-[21px] font-semibold leading-[1.19] tracking-[0.231px] text-[#1d1d1f]">
                Held-Out Test &amp; Cross-Validation Metrics
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="bg-[#fafafc] text-xs uppercase tracking-wider text-[#7a7a7a]">
                  <tr>
                    <th className="px-6 py-3 font-medium">Algorithm</th>
                    <th className="px-4 py-3 text-right font-medium">Accuracy</th>
                    <th className="px-4 py-3 text-right font-medium">Precision</th>
                    <th className="px-4 py-3 text-right font-medium">Recall</th>
                    <th className="px-4 py-3 text-right font-medium">F1</th>
                    <th className="px-4 py-3 text-right font-medium">Test ROC-AUC</th>
                    <th className="px-6 py-3 text-right font-medium">5-Fold CV ROC-AUC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#f0f0f0]">
                  {modelRows.map((m) => {
                    const isBest = m.algorithm === benchmark.best_algorithm
                    const isSelected = m.algorithm === activeModel?.algorithm
                    return (
                      <tr
                        key={m.algorithm}
                        onClick={() => setSelectedAlgo(m.algorithm)}
                        className={`cursor-pointer transition-colors ${
                          isSelected ? 'bg-[#f5f5f7]' : 'hover:bg-[#fafafc]'
                        }`}
                      >
                        <td className="px-6 py-3.5 font-medium text-[#1d1d1f]">
                          <span>{m.name}</span>
                          {isBest ? (
                            <span className="ml-2 rounded-full bg-[#0066cc]/10 px-2.5 py-0.5 text-[11px] font-semibold text-[#0066cc]">
                              Best AUC
                            </span>
                          ) : null}
                        </td>
                        <td className="tabular-nums px-4 py-3.5 text-right text-[#333333]">
                          {pct(m.accuracy)}
                        </td>
                        <td className="tabular-nums px-4 py-3.5 text-right text-[#333333]">
                          {pct(m.precision)}
                        </td>
                        <td className="tabular-nums px-4 py-3.5 text-right text-[#333333]">
                          {pct(m.recall)}
                        </td>
                        <td className="tabular-nums px-4 py-3.5 text-right text-[#333333]">
                          {pct(m.f1)}
                        </td>
                        <td className="tabular-nums px-4 py-3.5 text-right font-semibold text-[#1d1d1f]">
                          {m.roc_auc.toFixed(4)}
                        </td>
                        <td className="tabular-nums px-6 py-3.5 text-right text-[#7a7a7a]">
                          {m.cv_roc_auc_mean.toFixed(4)} ± {m.cv_roc_auc_std.toFixed(4)}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {activeModel ? (
            <section className="glass-card rounded-[18px] p-6">
              <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
                <h3 className="text-base font-semibold text-[#1d1d1f]">
                  Test Set Confusion Matrix — {activeModel.name}
                </h3>
                <span className="text-xs text-[#7a7a7a]">
                  Click any row above to inspect its confusion matrix
                </span>
              </div>
              <div className="mt-4 grid max-w-md grid-cols-2 gap-3 text-center">
                <div className="rounded-[11px] bg-[#34c759]/10 p-4">
                  <p className="text-xs font-medium text-[#1b7a34]">True Negative (TN)</p>
                  <p className="tabular-nums mt-1 text-2xl font-semibold text-[#1d1d1f]">
                    {activeModel.confusion_matrix[0][0]}
                  </p>
                </div>
                <div className="rounded-[11px] bg-[#ff9500]/10 p-4">
                  <p className="text-xs font-medium text-[#b25000]">False Positive (FP)</p>
                  <p className="tabular-nums mt-1 text-2xl font-semibold text-[#1d1d1f]">
                    {activeModel.confusion_matrix[0][1]}
                  </p>
                </div>
                <div className="rounded-[11px] bg-[#ff3b30]/10 p-4">
                  <p className="text-xs font-medium text-[#d70015]">False Negative (FN)</p>
                  <p className="tabular-nums mt-1 text-2xl font-semibold text-[#1d1d1f]">
                    {activeModel.confusion_matrix[1][0]}
                  </p>
                </div>
                <div className="rounded-[11px] bg-[#34c759]/10 p-4">
                  <p className="text-xs font-medium text-[#1b7a34]">True Positive (TP)</p>
                  <p className="tabular-nums mt-1 text-2xl font-semibold text-[#1d1d1f]">
                    {activeModel.confusion_matrix[1][1]}
                  </p>
                </div>
              </div>
            </section>
          ) : null}
        </>
      ) : null}
    </div>
  )
}
