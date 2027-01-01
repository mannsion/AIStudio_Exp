/**
 * Runs `work` over `items`, at most `limit` at a time, and answers the results in the items' order. The scout reads many store pages
 * (each waits its turn at Weightroom's request gate) and many library records; this keeps a burst small.
 */
export async function mapLimit<T, R>(items: readonly T[], limit: number, work: (item: T, index: number) => Promise<R>): Promise<R[]> {
  const results = new Array<R>(items.length)
  let next = 0
  const lanes = Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, async () => {
    while (next < items.length) {
      const index = next++
      results[index] = await work(items[index], index)
    }
  })
  await Promise.all(lanes)
  return results
}
