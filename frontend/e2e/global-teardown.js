import { rmSync } from 'node:fs'

export default async function globalTeardown(config) {
  const dataDir = config.metadata?.e2eDataDir
  if (dataDir) {
    rmSync(dataDir, { recursive: true, force: true })
    console.log('Removed isolated E2E data directory.')
  }
}
