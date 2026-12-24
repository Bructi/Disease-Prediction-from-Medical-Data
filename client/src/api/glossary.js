export async function lookupWikipediaTerm(rawQuery) {
  const query = rawQuery.trim()
  if (!query) throw new Error('Please enter a medical or statistical term.')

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

  return {
    title: data.title,
    description: data.description || '',
    extract: data.extract || 'No summary text available.',
    thumbnail: data.thumbnail?.source || null,
    url: data.content_urls?.desktop?.page || null,
    related: relatedTitles.filter((t) => t !== data.title).slice(0, 5),
  }
}
