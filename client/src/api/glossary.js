async function fetchAnimatedMedia(query) {
  try {
    const url = `https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrnamespace=6&gsrsearch=${encodeURIComponent(
      `${query} filetype:gif`
    )}&gsrlimit=6&prop=imageinfo&iiprop=url|mime|extmetadata&format=json&origin=*`
    const res = await fetch(url)
    if (!res.ok) return []
    const json = await res.json()
    const pages = Object.values(json?.query?.pages || {})
    return pages
      .map((p) => {
        const info = p?.imageinfo?.[0]
        if (!info?.url) return null
        const rawTitle = (p.title || '').replace(/^File:/, '').replace(/\.[^.]+$/, '')
        return {
          url: info.url,
          thumb: info.url,
          title: rawTitle.replace(/_/g, ' '),
          isAnimated: info.mime === 'image/gif' || info.url.toLowerCase().endsWith('.gif'),
          source: 'Wikimedia Commons',
        }
      })
      .filter(Boolean)
  } catch {
    return []
  }
}

async function fetchArticleDiagrams(title) {
  try {
    const url = `https://en.wikipedia.org/api/rest_v1/page/media-list/${encodeURIComponent(title)}`
    const res = await fetch(url)
    if (!res.ok) return []
    const json = await res.json()
    const items = Array.isArray(json?.items) ? json.items : []
    return items
      .filter((item) => item.type === 'image' && item.srcset?.length > 0)
      .slice(0, 6)
      .map((item) => {
        const best = item.srcset[item.srcset.length - 1]
        const rawSrc = best.src.startsWith('//') ? `https:${best.src}` : best.src
        const caption = item.caption?.text || item.title?.replace(/^File:/, '').replace(/_/g, ' ') || title
        return {
          url: rawSrc,
          thumb: item.srcset[0]?.src?.startsWith('//')
            ? `https:${item.srcset[0].src}`
            : item.srcset[0]?.src || rawSrc,
          title: caption,
          isAnimated: rawSrc.toLowerCase().endsWith('.gif'),
          source: 'Wikipedia Media',
        }
      })
  } catch {
    return []
  }
}

const glossaryCache = new Map()

export async function lookupWikipediaTerm(rawQuery) {
  const query = rawQuery.trim()
  if (!query) throw new Error('Please enter a medical or statistical term.')

  const cacheKey = query.toLowerCase()
  if (glossaryCache.has(cacheKey)) {
    return glossaryCache.get(cacheKey)
  }

  const directUrl = `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(query)}`
  let res = await fetch(directUrl)

  let data = res.ok ? await res.json() : null
  let relatedTitles = []

  const searchUrl = `https://en.wikipedia.org/w/api.php?action=opensearch&search=${encodeURIComponent(
    query
  )}&limit=6&namespace=0&format=json&origin=*`
  const searchRes = await fetch(searchUrl)
  if (searchRes.ok) {
    const searchJson = await searchRes.json()
    relatedTitles = Array.isArray(searchJson?.[1]) ? searchJson[1] : []
  }

  if (!data || data.type === 'disambiguation') {
    const bestTitle = relatedTitles[0]
    if (!bestTitle) {
      throw new Error(`No encyclopedia entry found for "${query}". Try a broader term.`)
    }
    res = await fetch(
      `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(bestTitle)}`
    )
    if (!res.ok) {
      throw new Error(`Unable to load summary for "${bestTitle}".`)
    }
    data = await res.json()
  }

  // Fetch animated GIFs (Wikimedia Commons) + article diagrams (Wikipedia Media-List) in parallel
  const [gifs, diagrams] = await Promise.all([
    fetchAnimatedMedia(data.title),
    fetchArticleDiagrams(data.title),
  ])

  const seenUrls = new Set()
  const media = [...gifs, ...diagrams].filter((m) => {
    if (!m?.url || seenUrls.has(m.url)) return false
    seenUrls.add(m.url)
    return true
  })

  if (media.length === 0 && data.thumbnail?.source) {
    media.push({
      url: data.originalimage?.source || data.thumbnail.source,
      thumb: data.thumbnail.source,
      title: data.title,
      isAnimated: false,
      source: 'Wikipedia Summary',
    })
  }

  const entry = {
    title: data.title,
    description: data.description || '',
    extract: data.extract || 'No summary text available.',
    thumbnail: data.thumbnail?.source || null,
    media: media.slice(0, 8),
    url: data.content_urls?.desktop?.page || null,
    related: relatedTitles.filter((t) => t !== data.title).slice(0, 5),
  }
  glossaryCache.set(cacheKey, entry)
  return entry
}

export async function lookupMedicationOpenFDA(rawName) {
  const query = rawName.trim()
  if (!query) throw new Error('Please enter a medication name.')

  const cacheKey = `fda:${query.toLowerCase()}`
  if (glossaryCache.has(cacheKey)) {
    return glossaryCache.get(cacheKey)
  }

  const urls = [
    `https://api.fda.gov/drug/label.json?search=openfda.generic_name:${encodeURIComponent(
      query
    )}+OR+openfda.brand_name:${encodeURIComponent(query)}&limit=1`,
    `https://api.fda.gov/drug/label.json?search=${encodeURIComponent(query)}&limit=1`,
  ]

  let record = null
  for (const url of urls) {
    const res = await fetch(url)
    if (res.ok) {
      const json = await res.json()
      if (json?.results?.[0]) {
        record = json.results[0]
        break
      }
    }
  }

  if (!record) {
    throw new Error(`No FDA drug label found for "${query}". Try a generic name like Metformin or Atorvastatin.`)
  }

  const cleanField = (arr, maxLen = 700) => {
    const text = Array.isArray(arr) ? arr.join(' ') : ''
    if (!text) return ''
    return text.length > maxLen ? `${text.slice(0, maxLen).trim()}...` : text
  }

  const fdaEntry = {
    brandName: record.openfda?.brand_name?.[0] || query,
    genericName: record.openfda?.generic_name?.[0] || '',
    manufacturer: record.openfda?.manufacturer_name?.[0] || '',
    purpose: cleanField(record.purpose || record.indications_and_usage, 650),
    warnings: cleanField(record.warnings || record.warnings_and_cautions || record.boxed_warning, 650),
    dosage: cleanField(record.dosage_and_administration, 450),
  }

  glossaryCache.set(cacheKey, fdaEntry)
  return fdaEntry
}
