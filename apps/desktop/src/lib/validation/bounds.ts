import * as v from 'valibot'

/** Missing policy bounds mean persisted format validation; file reads have independent byte ceilings. */
export const text = (maximum?: number) => maximum === undefined ? v.string() : v.pipe(v.string(), v.maxLength(maximum))

export function list<T extends v.GenericSchema>(item: T, maximum?: number) {
  const schema = v.array(item)
  return maximum === undefined ? schema : v.pipe(schema, v.maxLength(maximum))
}

export const positiveInteger = v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(Number.MAX_SAFE_INTEGER))
