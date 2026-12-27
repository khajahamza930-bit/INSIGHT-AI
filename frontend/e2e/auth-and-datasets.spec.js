import { randomUUID } from 'node:crypto'
import { expect, test } from '@playwright/test'

const password = 'E2E-Strong-Password-2026'

async function registerAccount(page) {
  const email = 'e2e-' + randomUUID() + '@example.com'

  await page.goto('/')
  await page.getByRole('button', { name: 'Create account', exact: true }).last().click()
  await expect(page.getByRole('heading', { name: 'Create your account' })).toBeVisible()

  await page.locator('#auth-email').fill(email)
  await page.locator('#auth-password').fill(password)
  await page.locator('form.auth-form').getByRole('button', {
    name: 'Create account',
    exact: true,
  }).click()

  await expect(page.getByRole('heading', { name: 'Good to see you.' })).toBeVisible()
  return { email, password }
}

test('a new user can register and reach the dashboard', async ({ page }) => {
  await registerAccount(page)
  await expect(page.getByRole('button', { name: 'Sign out' })).toBeVisible()
})

test('invalid credentials show an authentication error', async ({ page }) => {
  await page.goto('/')
  await page.locator('#auth-email').fill('missing-' + randomUUID() + '@example.com')
  await page.locator('#auth-password').fill('Wrong-Password-2026')
  await page.locator('form.auth-form').getByRole('button', {
    name: 'Sign in',
    exact: true,
  }).click()

  await expect(page.getByRole('alert')).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Welcome back' })).toBeVisible()
})

test('a session survives refresh and the user can sign out and sign in again', async ({ page }) => {
  const account = await registerAccount(page)

  await page.reload()
  await expect(page.getByRole('heading', { name: 'Good to see you.' })).toBeVisible()

  await page.getByRole('button', { name: 'Sign out' }).click()
  await expect(page.getByRole('heading', { name: 'Welcome back' })).toBeVisible()

  await page.locator('#auth-email').fill(account.email)
  await page.locator('#auth-password').fill(account.password)
  await page.locator('form.auth-form').getByRole('button', {
    name: 'Sign in',
    exact: true,
  }).click()

  await expect(page.getByRole('heading', { name: 'Good to see you.' })).toBeVisible()
})

test('a user can upload a CSV and find it in the dataset library', async ({ page }) => {
  await registerAccount(page)

  await page.locator('input[type="file"][accept=".csv,.xlsx"]').setInputFiles({
    name: 'e2e-students.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from('student,score\nAmina,91\nBilal,84\n'),
  })

  await page.getByRole('button', { name: 'Datasets', exact: true }).click()
  await expect(page.getByText('e2e-students.csv', { exact: true })).toBeVisible()
})
