/** Scratch names and job ids: one path segment, no folders, no `..`, no hidden or partial-upload files. */
export class SpecError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'SpecError'
  }
}

const NAME = /^[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}$/

export function isValidName(name: unknown): name is string {
  return typeof name === 'string' && NAME.test(name) && !name.includes('..') && !name.endsWith('.part')
}

export function validateName(name: unknown, what = 'name'): string {
  if (!isValidName(name)) throw new SpecError(`Invalid ${what}: use letters, digits, "_", "-" and "." only (no folders, no "..").`)
  return name
}
