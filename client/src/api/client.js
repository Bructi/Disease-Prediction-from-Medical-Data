const API_BASE = '/api/v1'

class LRUCache {
  constructor(limit = 64) {
    this.limit = limit
    this.map = new Map()
  }

  get(key) {
    if (!this.map.has(key)) return undefined
    const val = this.map.get(key)
    this.map.delete(key)
    this.map.set(key, val)
    return val
  }

  set(key, val) {
    if (this.map.has(key)) this.map.delete(key)
    this.map.set(key, val)
    if (this.map.size > this.limit) {
      const oldestKey = this.map.keys().next().value
      this.map.delete(oldestKey)
    }
  }
}

const responseCache = new LRUCache(80)
const inflightRequests = new Map()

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

async function cachedCall(cacheKey, fetcher) {
  const hit = responseCache.get(cacheKey)
  if (hit !== undefined) return hit

  if (inflightRequests.has(cacheKey)) {
    return inflightRequests.get(cacheKey)
  }

  const promise = fetcher()
    .then((data) => {
      responseCache.set(cacheKey, data)
      return data
    })
    .finally(() => {
      inflightRequests.delete(cacheKey)
    })

  inflightRequests.set(cacheKey, promise)
  return promise
}

export async function fetchHealth() {
  const res = await request('/health')
  return res.data
}

export async function fetchDiseases() {
  return cachedCall('diseases', async () => {
    const res = await request('/diseases')
    return res.data
  })
}

export async function fetchBenchmarks(diseaseId) {
  const query = diseaseId ? `?disease=${encodeURIComponent(diseaseId)}` : ''
  return cachedCall(`benchmarks:${diseaseId || 'all'}`, async () => {
    const res = await request(`/benchmarks${query}`)
    return res.data
  })
}

export async function runPrediction({ disease, algorithm, features }) {
  const res = await request('/predictions', {
    method: 'POST',
    body: JSON.stringify({ disease, algorithm, features }),
  })
  return res.data
}

export async function fetchSensitivity({ disease, feature, base_features, steps = 17 }) {
  const key = `sensitivity:${disease}:${feature}:${steps}:${JSON.stringify(base_features)}`
  return cachedCall(key, async () => {
    const res = await request('/sensitivity', {
      method: 'POST',
      body: JSON.stringify({ disease, feature, base_features, steps }),
    })
    return res.data
  })
}

export async function fetchAnalytics({ disease, feature, yFeature }) {
  const params = new URLSearchParams({ disease })
  if (feature) params.set('feature', feature)
  if (yFeature) params.set('y_feature', yFeature)
  const qs = params.toString()
  return cachedCall(`analytics:${qs}`, async () => {
    const res = await request(`/analytics?${qs}`)
    return res.data
  })
}

export async function runBatchPrediction({ disease, algorithm, rows }) {
  const res = await request('/predictions/batch', {
    method: 'POST',
    body: JSON.stringify({ disease, algorithm, rows }),
  })
  return res.data
}

export async function fetchCounterfactual({ disease, features }) {
  const key = `counterfactual:${disease}:${JSON.stringify(features)}`
  return cachedCall(key, async () => {
    const res = await request('/counterfactual', {
      method: 'POST',
      body: JSON.stringify({ disease, features }),
    })
    return res.data
  })
}

export async function fetchThresholds(diseaseId) {
  return cachedCall(`thresholds:${diseaseId}`, async () => {
    const res = await request(`/thresholds?disease=${encodeURIComponent(diseaseId)}`)
    return res.data
  })
}
