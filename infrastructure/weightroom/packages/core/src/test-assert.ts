import { deepStrictEqual, notDeepStrictEqual, strictEqual } from 'node:assert/strict'

export function assert(expr: unknown, msg?: string): asserts expr {
  if (!expr) throw new Error(msg ?? 'Assertion failed')
}

export function assertFalse(expr: unknown, msg?: string): void {
  if (expr) throw new Error(msg ?? `Expected falsy value, got ${String(expr)}`)
}

export function assertExists<T>(actual: T, msg?: string): asserts actual is NonNullable<T> {
  if (actual === null || actual === undefined) throw new Error(msg ?? 'Expected value to exist')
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

export function assertAlmostEquals(actual: number, expected: number, tolerance = 1e-7, msg?: string): void {
  if (Math.abs(actual - expected) > tolerance) {
    throw new Error(msg ?? `Expected ${actual} to be within ${tolerance} of ${expected}`)
  }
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
  if (typeof errorClassOrMsg === 'function') {
    if (!(caught instanceof errorClassOrMsg)) {
      throw new Error(`Expected error to be instance of ${errorClassOrMsg.name}, got ${err.name}: ${err.message}`)
    }
    if (msgIncludes && !err.message.includes(msgIncludes)) {
      throw new Error(`Expected error message ${JSON.stringify(err.message)} to include ${JSON.stringify(msgIncludes)}`)
    }
  } else if (typeof errorClassOrMsg === 'string') {
    if (!err.message.includes(errorClassOrMsg)) {
      throw new Error(`Expected error message ${JSON.stringify(err.message)} to include ${JSON.stringify(errorClassOrMsg)}`)
    }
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
  if (typeof errorClassOrMsg === 'function') {
    if (!(caught instanceof errorClassOrMsg)) {
      throw new Error(`Expected error to be instance of ${errorClassOrMsg.name}, got ${err.name}: ${err.message}`)
    }
    if (msgIncludes && !err.message.includes(msgIncludes)) {
      throw new Error(`Expected error message ${JSON.stringify(err.message)} to include ${JSON.stringify(msgIncludes)}`)
    }
  } else if (typeof errorClassOrMsg === 'string') {
    if (!err.message.includes(errorClassOrMsg)) {
      throw new Error(`Expected error message ${JSON.stringify(err.message)} to include ${JSON.stringify(errorClassOrMsg)}`)
    }
  }
  return err
}
