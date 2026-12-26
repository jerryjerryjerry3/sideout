/** True in the public build (scripts/export_site.py): static data, YouTube video, no editing. */
export const HOSTED = import.meta.env.VITE_HOSTED === '1'

/** Gzipped JSON file → object. */
export async function fetchPacked<T>(url: string): Promise<T> {
  const r = await fetch(url)
  if (!r.ok || !r.body) throw new Error(r.statusText || 'not found')
  return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).json()
}
