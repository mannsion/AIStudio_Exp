import { desktopBootstrap } from '../policies/bootstrap'

export function validateSecretId(id: unknown): string {
  if (typeof id !== 'string' || !/^[a-zA-Z0-9._-]+$/.test(id) || id.length > desktopBootstrap.secrets.idChars ||
    ['__proto__', 'prototype', 'constructor'].includes(id)) {
    throw new Error('Invalid secret identifier.')
  }
  return id
}

export function validateSecretValue(value: unknown): string {
  if (typeof value !== 'string' || value.length > desktopBootstrap.secrets.valueChars) {
    throw new Error(`Secret values must be text no longer than ${desktopBootstrap.secrets.valueChars} characters.`)
  }
  if (/^\$(?:[A-Za-z_][A-Za-z0-9_]*|\{[A-Za-z_][A-Za-z0-9_]*\})$/.test(value.trim())) {
    throw new Error('Environment references are not supported. Store the credential itself in the secrets file.')
  }
  return value
}
