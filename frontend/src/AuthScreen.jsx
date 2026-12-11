import { useState } from 'react'
import { Activity, ArrowRight, Eye, EyeOff, LoaderCircle, ShieldCheck } from 'lucide-react'
import './AuthScreen.css'

const API_BASE = import.meta.env.VITE_API_URL || ''

function AuthScreen({ onAuthenticated, notice = '' }) {
  const [mode, setMode] = useState('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const isRegister = mode === 'register'

  async function handleSubmit(event) {
    event.preventDefault()
    setError('')

    const normalizedEmail = email.trim().toLowerCase()

    if (!normalizedEmail || !password) {
      setError('Please enter your email address and password.')
      return
    }

    if (isRegister && password.length < 8) {
      setError('Your password must contain at least 8 characters.')
      return
    }

    setLoading(true)

    try {
      const response = await fetch(
        `${API_BASE}/auth/${isRegister ? 'register' : 'login'}`,
        {
          method: 'POST',
          credentials: 'include',
          headers: {
            'Content-Type': 'application/json',
            Accept: 'application/json',
          },
          body: JSON.stringify({
            email: normalizedEmail,
            password,
          }),
        },
      )

      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(
          result.detail || 'Authentication failed. Please try again.',
        )
      }

      if (!result.user) {
        throw new Error('The server returned an invalid account response.')
      }

      onAuthenticated(result.user)
    } catch (requestError) {
      setError(
        requestError.message ||
        'Unable to connect to INSIGHT-AI. Please try again.',
      )
    } finally {
      setLoading(false)
    }
  }

  function switchMode(nextMode) {
    setMode(nextMode)
    setError('')
    setPassword('')
  }

  return (
    <main className="auth-screen">
      <div className="auth-background-glow auth-glow-one" />
      <div className="auth-background-glow auth-glow-two" />

      <section className="auth-layout">
        <div className="auth-brand-panel">
          <div className="auth-brand">
            <div className="auth-brand-mark">
              <Activity size={23} strokeWidth={2.4} />
            </div>
            <div>
              <div className="auth-brand-name">insight<span>.</span>ai</div>
              <div className="auth-brand-caption">DATA INTELLIGENCE</div>
            </div>
          </div>

          <div className="auth-intro">
            <span className="auth-eyebrow">
              <span /> YOUR DATA WORKSPACE
            </span>
            <h1>
              Make sense of
              <span> your data.</span>
            </h1>
            <p>
              Explore datasets, understand patterns, clean your data,
              and build machine learning models in one workspace.
            </p>
          </div>

          <div className="auth-feature">
            <div className="auth-feature-icon">
              <ShieldCheck size={19} />
            </div>
            <div>
              <strong>Your account, your workspace</strong>
              <span>Secure sign-in with server-managed sessions.</span>
            </div>
          </div>

          <div className="auth-decoration" aria-hidden="true">
            <div className="auth-decoration-card">
              <div className="auth-decoration-label">DATA OVERVIEW</div>
              <div className="auth-decoration-bars">
                {[38, 65, 48, 82, 58, 95, 70].map((height, index) => (
                  <span key={index} style={{ height: `${height}%` }} />
                ))}
              </div>
              <div className="auth-decoration-footer">
                <span>INSIGHT ENGINE</span>
                <span className="auth-live-dot" />
              </div>
            </div>
          </div>
        </div>

        <div className="auth-form-panel">
          <div className="auth-form-heading">
            <span className="auth-mobile-brand">INSIGHT-AI ACCOUNT</span>
            <h2>{isRegister ? 'Create your account' : 'Welcome back'}</h2>
            <p>
              {isRegister
                ? 'Create an account to start your workspace.'
                : 'Sign in to continue to your data workspace.'}
            </p>
          </div>

          {notice && (
            <div className="auth-notice" role="status">
              {notice}
            </div>
          )}

          {error && (
            <div className="auth-error" role="alert">
              {error}
            </div>
          )}

          <form className="auth-form" onSubmit={handleSubmit}>
            <label htmlFor="auth-email">Email address</label>
            <input
              id="auth-email"
              type="email"
              autoComplete="email"
              placeholder="you@example.com"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              maxLength={254}
              required
              disabled={loading}
            />

            <div className="auth-password-label">
              <label htmlFor="auth-password">Password</label>
              {isRegister && <span>At least 8 characters</span>}
            </div>

            <div className="auth-password-field">
              <input
                id="auth-password"
                type={showPassword ? 'text' : 'password'}
                autoComplete={isRegister ? 'new-password' : 'current-password'}
                placeholder="Enter your password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                minLength={isRegister ? 8 : 1}
                maxLength={128}
                required
                disabled={loading}
              />
              <button
                type="button"
                className="auth-password-toggle"
                onClick={() => setShowPassword((visible) => !visible)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
                disabled={loading}
              >
                {showPassword ? <EyeOff size={17} /> : <Eye size={17} />}
              </button>
            </div>

            <button
              className="auth-submit"
              type="submit"
              disabled={loading}
            >
              {loading ? (
                <>
                  <LoaderCircle size={17} className="auth-spinner" />
                  {isRegister ? 'Creating account...' : 'Signing in...'}
                </>
              ) : (
                <>
                  {isRegister ? 'Create account' : 'Sign in'}
                  <ArrowRight size={17} />
                </>
              )}
            </button>
          </form>

          <div className="auth-switch">
            {isRegister ? 'Already have an account?' : "Don't have an account?"}
            <button
              type="button"
              onClick={() => switchMode(isRegister ? 'login' : 'register')}
              disabled={loading}
            >
              {isRegister ? 'Sign in' : 'Create account'}
            </button>
          </div>

          <div className="auth-form-footer">
            <span>INSIGHT-AI</span>
            <span>DATA INTELLIGENCE PLATFORM</span>
          </div>
        </div>
      </section>
    </main>
  )
}

export default AuthScreen
