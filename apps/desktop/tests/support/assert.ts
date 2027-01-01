import { deepStrictEqual, notDeepStrictEqual, strictEqual } from 'node:assert/strict'

export function assert(expr: unknown, msg?: string): asserts expr {
  if (!expr) throw new Error(msg ?? 'Assertion failed')
}

export function assertEquals<T>(actual: T, expected: T, msg?: string): void {
  deepStrictEqual(actual, expected, msg)
}

export function assertNotEquals<T>(actual: T, expected: T, msg?: string): void {
  notDeepStrictEqual(actual, expected, msg)
}

export function assertStrictEquals<T>(actual: T, expected: T, msg?: string): void {
  strictEqual(actual, expected, msg)
}

export function assertStringIncludes(actual: string, expected: string, msg?: string): void {
  if (!actual.includes(expected)) {
    throw new Error(msg ?? `Expected ${JSON.stringify(actual)} to include ${JSON.stringify(expected)}`)
  }
}

export function assertThrows(
  fn: () => unknown,
  errorClassOrMsg?: (new (...args: any[]) => Error) | string,
  msgIncludes?: string,
): Error {
  let caught: unknown
  let threw = false
  try {
    fn()
  } catch (err) {
    threw = true
    caught = err
  }
  if (!threw) throw new Error('Expected function to throw')
  const err = caught instanceof Error ? caught : new Error(String(caught))
  if (typeof errorClassOrMsg === 'function' && !(caught instanceof errorClassOrMsg)) {
    throw new Error(`Expected ${errorClassOrMsg.name}, got ${err.name}: ${err.message}`)
  }
  const needle = typeof errorClassOrMsg === 'string' ? errorClassOrMsg : msgIncludes
  if (needle && !err.message.includes(needle)) {
    throw new Error(`Expected ${JSON.stringify(err.message)} to include ${JSON.stringify(needle)}`)
  }
  return err
}

export async function assertRejects(
  fn: () => Promise<unknown>,
  errorClassOrMsg?: (new (...args: any[]) => Error) | string,
  msgIncludes?: string,
): Promise<Error> {
  let caught: unknown
  let threw = false
  try {
    await fn()
  } catch (err) {
    threw = true
    caught = err
  }
  if (!threw) throw new Error('Expected promise to reject')
  const err = caught instanceof Error ? caught : new Error(String(caught))
  if (typeof errorClassOrMsg === 'function' && !(caught instanceof errorClassOrMsg)) {
    throw new Error(`Expected ${errorClassOrMsg.name}, got ${err.name}: ${err.message}`)
  }
  const needle = typeof errorClassOrMsg === 'string' ? errorClassOrMsg : msgIncludes
  if (needle && !err.message.includes(needle)) {
    throw new Error(`Expected ${JSON.stringify(err.message)} to include ${JSON.stringify(needle)}`)
  }
  return err
}
