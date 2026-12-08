import { useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertCircle,
  ArrowUpRight,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  CircleHelp,
  Database,
  FileSpreadsheet,
  LayoutDashboard,
  LoaderCircle,
  Menu,
  RefreshCw,
  Search,
  Settings,
  Sparkles,
  Upload,
  X,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import './App.css'

const API_BASE = import.meta.env.VITE_API_URL || ''

function App() {
  const fileInputRef = useRef(null)
  const [dataset, setDataset] = useState(null)
  const [summary, setSummary] = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const [activeNav, setActiveNav] = useState('Overview')
  const [search, setSearch] = useState('')
  const [mobileMenu, setMobileMenu] = useState(false)

  const numericColumn = summary?.numeric_columns?.[0]

  const chartData = useMemo(() => {
    if (!numericColumn || !preview?.rows) return []

    return preview.rows
      .map((row, index) => ({
        name: `Row ${index + 1}`,
        value: Number(row[numericColumn]),
      }))
      .filter((row) => Number.isFinite(row.value))
      .slice(0, 20)
  }, [numericColumn, preview])

  const filteredRows = useMemo(() => {
    if (!preview?.rows) return []

    const query = search.trim().toLowerCase()
    if (!query) return preview.rows

    return preview.rows.filter((row) =>
      Object.values(row).some((value) =>
        String(value ?? '').toLowerCase().includes(query),
      ),
    )
  }, [preview, search])

  async function loadDataset(datasetInfo) {
    const [summaryResponse, previewResponse] = await Promise.all([
      fetch(`${API_BASE}/datasets/${datasetInfo.dataset_id}/summary`),
      fetch(`${API_BASE}/datasets/${datasetInfo.dataset_id}/preview?limit=100`),
    ])

    if (!summaryResponse.ok || !previewResponse.ok) {
      throw new Error('The dataset was uploaded, but its analysis could not be loaded.')
    }

    const [summaryData, previewData] = await Promise.all([
      summaryResponse.json(),
      previewResponse.json(),
    ])

    setDataset(datasetInfo)
    setSummary(summaryData)
    setPreview(previewData)
    setSearch('')
  }

  async function handleUpload(selectedFile) {
    if (!selectedFile) return

    const extension = selectedFile.name.split('.').pop()?.toLowerCase()
    if (!['csv', 'xlsx'].includes(extension)) {
      setError('Please select a CSV or XLSX file.')
      return
    }

    if (selectedFile.size > 20 * 1024 * 1024) {
      setError('The maximum upload size is 20 MB.')
      return
    }

    setLoading(true)
    setError('')

    try {
      const formData = new FormData()
      formData.append('file', selectedFile)

      const response = await fetch(`${API_BASE}/datasets/upload`, {
        method: 'POST',
        body: formData,
      })

      const result = await response.json()

      if (!response.ok) {
        throw new Error(result.detail || 'Dataset upload failed.')
      }

      await loadDataset(result)
      setActiveNav('Overview')
    } catch (uploadError) {
      setError(
        uploadError.message ||
          'Could not connect to INSIGHT-AI. Make sure the backend is running.',
      )
    } finally {
      setLoading(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  function handleFileInput(event) {
    handleUpload(event.target.files?.[0])
  }

  function handleDrop(event) {
    event.preventDefault()
    setDragging(false)
    handleUpload(event.dataTransfer.files?.[0])
  }

  function resetDataset() {
    setDataset(null)
    setSummary(null)
    setPreview(null)
    setSearch('')
    setError('')
  }

  const navigation = [
    { label: 'Overview', icon: LayoutDashboard },
    { label: 'Datasets', icon: Database },
    { label: 'Analytics', icon: BarChart3 },
  ]

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileMenu ? 'sidebar-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark">
            <Activity size={22} strokeWidth={2.4} />
          </div>
          <div>
            <div className="brand-name">insight<span>.</span>ai</div>
            <div className="brand-caption">DATA INTELLIGENCE</div>
          </div>
          <button
            className="mobile-close icon-button"
            onClick={() => setMobileMenu(false)}
            aria-label="Close menu"
          >
            <X size={18} />
          </button>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <div className="workspace-switch">
          <div className="workspace-avatar">H</div>
          <div className="workspace-info">
            <strong>My workspace</strong>
            <span>Personal account</span>
          </div>
          <ChevronDown size={15} />
        </div>

        <div className="nav-section-label">MENU</div>
        <nav className="main-nav">
          {navigation.map(({ label, icon: Icon }) => (
            <button
              key={label}
              className={`nav-link ${activeNav === label ? 'active' : ''}`}
              onClick={() => {
                setActiveNav(label)
                setMobileMenu(false)
              }}
            >
              <Icon size={18} />
              <span>{label}</span>
              {label === 'Datasets' && dataset && (
                <span className="nav-count">1</span>
              )}
            </button>
          ))}
        </nav>

        <div className="nav-section-label tools-label">PREFERENCES</div>
        <nav className="main-nav">
          <button className="nav-link" onClick={() => setError('Settings are coming soon.')}>
            <Settings size={18} />
            <span>Settings</span>
          </button>
          <button className="nav-link" onClick={() => setError('Help center is coming soon.')}>
            <CircleHelp size={18} />
            <span>Help center</span>
          </button>
        </nav>

        <div className="sidebar-bottom">
          <div className="upgrade-card">
            <div className="upgrade-icon"><Sparkles size={17} /></div>
            <strong>More insights await</strong>
            <p>AI-powered analysis is part of our next milestone.</p>
            <span className="coming-soon">COMING SOON</span>
          </div>
          <div className="profile">
            <div className="profile-avatar">H</div>
            <div className="profile-info">
              <strong>My account</strong>
              <span>Free workspace</span>
            </div>
            <button className="icon-button" aria-label="Account options">
              <Settings size={17} />
            </button>
          </div>
        </div>
      </aside>

      {mobileMenu && (
        <button
          className="mobile-overlay"
          onClick={() => setMobileMenu(false)}
          aria-label="Close navigation"
        />
      )}

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu-button icon-button"
              onClick={() => setMobileMenu(true)}
              aria-label="Open menu"
            >
              <Menu size={20} />
            </button>
            <div className="breadcrumb">
              Workspace <span>/</span> <strong>{activeNav}</strong>
            </div>
          </div>
          <div className="topbar-right">
            <div className="system-status">
              <span className="status-dot" />
              All systems operational
            </div>
            <div className="topbar-divider" />
            <div className="topbar-avatar">H</div>
          </div>
        </header>

        <div className="page-content">
          <section className="page-heading">
            <div>
              <div className="eyebrow"><span /> YOUR DATA, MADE CLEAR</div>
              <h1>{activeNav === 'Datasets' ? 'Your datasets' : activeNav === 'Analytics' ? 'Analytics' : 'Good to see you.'}</h1>
              <p>
                {activeNav === 'Datasets'
                  ? 'Manage and explore your uploaded data.'
                  : activeNav === 'Analytics'
                    ? 'Explore patterns and understand your data.'
                    : 'Turn raw data into meaningful insights.'}
              </p>
            </div>
            <button
              className="primary-button heading-button"
              onClick={() => fileInputRef.current?.click()}
              disabled={loading}
            >
              <Upload size={17} />
              Upload dataset
            </button>
          </section>

          {error && (
            <div className="error-banner" role="alert">
              <AlertCircle size={18} />
              <span>{error}</span>
              <button onClick={() => setError('')} aria-label="Dismiss error">
                <X size={17} />
              </button>
            </div>
          )}

          {!dataset ? (
            <>
              <section className="welcome-panel">
                <div className="welcome-copy">
                  <div className="welcome-tag"><Sparkles size={14} /> YOUR ANALYTICS WORKSPACE</div>
                  <h2>Every dataset has<br />a story to tell<span>.</span></h2>
                  <p>
                    Start with your data. We'll help you explore it, understand
                    what's inside, and uncover the details that matter.
                  </p>
                  <button
                    className="welcome-button"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={loading}
                  >
                    {loading ? <LoaderCircle className="spin" size={18} /> : <Upload size={18} />}
                    {loading ? 'Analysing dataset...' : 'Upload your first dataset'}
                    {!loading && <ArrowUpRight size={17} />}
                  </button>
                  <div className="file-support">
                    <span><CheckCircle2 size={14} /> CSV files</span>
                    <span><CheckCircle2 size={14} /> Excel XLSX</span>
                    <span>Up to 20 MB</span>
                  </div>
                </div>
                <div className="welcome-visual" aria-hidden="true">
                  <div className="visual-glow" />
                  <div className="visual-card visual-card-back">
                    <div className="mini-chart-title">DATA OVERVIEW</div>
                    <div className="mini-bars">
                      {[34, 55, 42, 78, 60, 90, 68, 100, 76].map((height, index) => (
                        <span key={index} style={{ height: `${height}%` }} />
                      ))}
                    </div>
                  </div>
                  <div className="visual-card visual-card-front">
                    <div className="visual-card-header">
                      <span className="visual-icon"><BarChart3 size={17} /></span>
                      <span>INSIGHTS</span>
                      <span className="visual-live">LIVE</span>
                    </div>
                    <div className="visual-number">Explore<span>.</span></div>
                    <div className="visual-caption">Your data starts here</div>
                    <div className="visual-line"><span /></div>
                  </div>
                  <div className="visual-orbit orbit-one" />
                  <div className="visual-orbit orbit-two" />
                </div>
              </section>

              <section className="section-heading">
                <div>
                  <h3>Get started</h3>
                  <p>Your analysis journey begins with three simple steps.</p>
                </div>
              </section>
              <section className="steps-grid">
                <div className="step-card">
                  <div className="step-icon"><Upload size={19} /></div>
                  <span className="step-number">01</span>
                  <h4>Upload your data</h4>
                  <p>Bring your CSV or Excel file into your workspace securely.</p>
                </div>
                <div className="step-card">
                  <div className="step-icon"><Database size={19} /></div>
                  <span className="step-number">02</span>
                  <h4>Explore your dataset</h4>
                  <p>Review rows, columns, missing values and data quality.</p>
                </div>
                <div className="step-card">
                  <div className="step-icon"><BarChart3 size={19} /></div>
                  <span className="step-number">03</span>
                  <h4>Discover insights</h4>
                  <p>Visualize your data and prepare for deeper analysis.</p>
                </div>
              </section>

              <section
                className={`dropzone ${dragging ? 'dropzone-active' : ''}`}
                onDragOver={(event) => {
                  event.preventDefault()
                  setDragging(true)
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={handleDrop}
              >
                <div className="dropzone-icon"><FileSpreadsheet size={21} /></div>
                <div>
                  <strong>Have a dataset ready?</strong>
                  <p>Drag and drop your file here, or <button onClick={() => fileInputRef.current?.click()}>browse files</button></p>
                </div>
              </section>
            </>
          ) : (
            <>
              <section className="dataset-banner">
                <div className="dataset-file-icon"><FileSpreadsheet size={22} /></div>
                <div className="dataset-file-info">
                  <strong>{dataset.filename}</strong>
                  <span>Successfully uploaded · {dataset.columns} columns</span>
                </div>
                <div className="dataset-banner-actions">
                  <span className="success-label"><CheckCircle2 size={15} /> Analysed</span>
                  <button className="secondary-button" onClick={resetDataset}>Remove dataset</button>
                </div>
              </section>

              <section className="stats-grid">
                <div className="stat-card">
                  <div className="stat-top"><span>Total rows</span><div className="stat-icon blue"><Database size={17} /></div></div>
                  <strong>{summary.rows.toLocaleString()}</strong>
                  <span className="stat-foot">Records in your dataset</span>
                </div>
                <div className="stat-card">
                  <div className="stat-top"><span>Total columns</span><div className="stat-icon purple"><BarChart3 size={17} /></div></div>
                  <strong>{summary.columns.toLocaleString()}</strong>
                  <span className="stat-foot">Available data fields</span>
                </div>
                <div className="stat-card">
                  <div className="stat-top"><span>Missing values</span><div className="stat-icon orange"><AlertCircle size={17} /></div></div>
                  <strong>{summary.total_missing_values.toLocaleString()}</strong>
                  <span className="stat-foot">Empty cells detected</span>
                </div>
                <div className="stat-card">
                  <div className="stat-top"><span>Duplicate rows</span><div className="stat-icon green"><RefreshCw size={17} /></div></div>
                  <strong>{summary.duplicate_rows.toLocaleString()}</strong>
                  <span className="stat-foot">Repeated records</span>
                </div>
              </section>

              <section className="analysis-grid">
                <div className="content-card chart-card">
                  <div className="card-heading">
                    <div>
                      <h3>Data distribution</h3>
                      <p>{numericColumn ? `Preview of ${numericColumn}` : 'Numeric column analysis'}</p>
                    </div>
                    <span className="chart-badge">PREVIEW</span>
                  </div>
                  {chartData.length > 0 ? (
                    <div className="chart-container">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={chartData} margin={{ top: 12, right: 8, left: -18, bottom: 0 }}>
                          <CartesianGrid stroke="#263343" strokeDasharray="3 5" vertical={false} />
                          <XAxis dataKey="name" tick={{ fill: '#8291a5', fontSize: 11 }} axisLine={false} tickLine={false} />
                          <YAxis tick={{ fill: '#8291a5', fontSize: 11 }} axisLine={false} tickLine={false} />
                          <Tooltip
                            contentStyle={{ background: '#111d2b', border: '1px solid #2b3b4e', borderRadius: 10, color: '#f0f5fb' }}
                            cursor={{ fill: 'rgba(45, 212, 191, 0.07)' }}
                          />
                          <Bar dataKey="value" fill="#36cdb5" radius={[5, 5, 0, 0]} maxBarSize={30} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <div className="empty-chart">
                      <BarChart3 size={28} />
                      <strong>No numeric columns found</strong>
                      <span>Upload a dataset with numeric fields to see a chart.</span>
                    </div>
                  )}
                </div>

                <div className="content-card quality-card">
                  <div className="card-heading">
                    <div>
                      <h3>Data quality</h3>
                      <p>Dataset health overview</p>
                    </div>
                    <Activity size={18} className="muted-icon" />
                  </div>
                  <div className="quality-total">
                    <strong>{summary.total_missing_values === 0 ? '100%' : `${Math.max(0, Math.round((1 - summary.total_missing_values / Math.max(1, summary.rows * summary.columns)) * 100))}%`}</strong>
                    <span>Completeness estimate</span>
                  </div>
                  <div className="quality-track">
                    <span style={{ width: `${Math.max(0, 100 - (summary.total_missing_values / Math.max(1, summary.rows * summary.columns)) * 100)}%` }} />
                  </div>
                  <div className="quality-list">
                    <div><span><i className="quality-dot green-dot" /> Complete cells</span><strong>{(summary.rows * summary.columns - summary.total_missing_values).toLocaleString()}</strong></div>
                    <div><span><i className="quality-dot orange-dot" /> Missing cells</span><strong>{summary.total_missing_values.toLocaleString()}</strong></div>
                    <div><span><i className="quality-dot purple-dot" /> Numeric fields</span><strong>{summary.numeric_columns.length}</strong></div>
                  </div>
                </div>
              </section>

              <section className="content-card table-card">
                <div className="card-heading table-heading">
                  <div>
                    <h3>Dataset preview</h3>
                    <p>Showing up to 100 records from your dataset</p>
                  </div>
                  <div className="table-actions">
                    <div className="search-box">
                      <Search size={15} />
                      <input
                        value={search}
                        onChange={(event) => setSearch(event.target.value)}
                        placeholder="Search rows..."
                      />
                    </div>
                    <span className="record-count">{filteredRows.length} rows</span>
                  </div>
                </div>
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th className="row-number">#</th>
                        {preview.columns.map((column) => <th key={column}>{column}</th>)}
                      </tr>
                    </thead>
                    <tbody>
                      {filteredRows.map((row, index) => (
                        <tr key={index}>
                          <td className="row-number">{index + 1}</td>
                          {preview.columns.map((column) => (
                            <td key={column}>{row[column] == null ? <span className="null-value">NULL</span> : String(row[column])}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {filteredRows.length === 0 && <div className="no-results">No matching rows found.</div>}
                </div>
              </section>

              <section className="content-card columns-card">
                <div className="card-heading">
                  <div>
                    <h3>Column overview</h3>
                    <p>Fields detected in your dataset</p>
                  </div>
                  <span className="record-count">{summary.columns} columns</span>
                </div>
                <div className="columns-list">
                  {summary.column_names.map((column) => (
                    <div className="column-item" key={column}>
                      <div className="column-name"><Database size={15} /><strong>{column}</strong></div>
                      <span className="column-type">{summary.numeric_columns.includes(column) ? 'NUMERIC' : 'FIELD'}</span>
                      <span className="column-missing">{summary.missing_values[column] || 0} missing</span>
                    </div>
                  ))}
                </div>
              </section>
            </>
          )}

          <footer className="page-footer">
            <span>© 2026 INSIGHT-AI</span>
            <span>Built to make data make sense.</span>
            <span className="footer-status"><span className="status-dot" /> Workspace ready</span>
          </footer>
        </div>
      </main>

      <input
        ref={fileInputRef}
        className="hidden-input"
        type="file"
        accept=".csv,.xlsx"
        onChange={handleFileInput}
      />
    </div>
  )
}

export default App