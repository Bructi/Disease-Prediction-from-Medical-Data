const API_BASE = '/api/v1'

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  })

  const payload = await response.json().catch(() => null)

  if (!response.ok) {
    const message = payload?.error?.message || `Request failed with status ${response.status}`
    const details = payload?.error?.details || []
    const err = new Error(message)
    err.details = details
    err.status = response.status
    throw err
  }

  return payload
}

export async function fetchHealth() {
  const res = await request('/health')
  return res.data
}

export async function fetchDiseases() {
  const res = await request('/diseases')
  return res.data
}

export async function fetchBenchmarks(diseaseId) {
  const query = diseaseId ? `?disease=${encodeURIComponent(diseaseId)}` : ''
  const res = await request(`/benchmarks${query}`)
  return res.data
}

export async function runPrediction({ disease, algorithm, features }) {
  const res = await request('/predictions', {
    method: 'POST',
    body: JSON.stringify({ disease, algorithm, features }),
  })
  return res.data
}

export async function fetchSensitivity({ disease, feature, base_features, steps = 17 }) {
  const res = await request('/sensitivity', {
    method: 'POST',
    body: JSON.stringify({ disease, feature, base_features, steps }),
  })
  return res.data
}

export async function fetchAnalytics({ disease, feature, yFeature }) {
  const params = new URLSearchParams({ disease })
  if (feature) params.set('feature', feature)
  if (yFeature) params.set('y_feature', yFeature)
  const res = await request(`/analytics?${params.toString()}`)
  return res.data
}

export async function runBatchPrediction({ disease, algorithm, rows }) {
  const res = await request('/predictions/batch', {
    method: 'POST',
    body: JSON.stringify({ disease, algorithm, rows }),
  })
  return res.data
}
