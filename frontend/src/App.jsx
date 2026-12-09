import { useMemo, useRef, useState } from 'react'
import {
  Activity,
  BrainCircuit,
  Play,
  Send,
  AlertCircle,
  ArrowUpRight,
  BarChart3,
  CheckCircle2,
  Download,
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
  const PREVIEW_PAGE_SIZE = 20
  const fileInputRef = useRef(null)
  const datasetLoadRequestRef = useRef(0)
  const distributionRequestRef = useRef(0)
  const [dataset, setDataset] = useState(null)
  const [summary, setSummary] = useState(null)
  const [edaReport, setEdaReport] = useState(null)
  const [edaLoading, setEdaLoading] = useState(false)
  const [edaError, setEdaError] = useState('')
  const [preview, setPreview] = useState(null)
  const [previewPage, setPreviewPage] = useState(0)
  const [distribution, setDistribution] = useState(null)
  const [distributionColumn, setDistributionColumn] = useState('')
  const [distributionBins, setDistributionBins] = useState(10)
  const [distributionLoading, setDistributionLoading] = useState(false)
  const [distributionError, setDistributionError] = useState('')
  const [loading, setLoading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const [activeNav, setActiveNav] = useState('Overview')
  const [search, setSearch] = useState('')
  const [mobileMenu, setMobileMenu] = useState(false)
  const [targetColumn, setTargetColumn] = useState('')
  const [trainingTask, setTrainingTask] = useState('auto')
  const [training, setTraining] = useState(false)
  const [trainingError, setTrainingError] = useState('')
  const [modelResult, setModelResult] = useState(null)
  const [predictionValues, setPredictionValues] = useState({})
  const [predicting, setPredicting] = useState(false)
  const [predictionError, setPredictionError] = useState('')
  const [predictionResult, setPredictionResult] = useState(null)
  const [cleaningMissing, setCleaningMissing] = useState({})
  const [cleaningTypes, setCleaningTypes] = useState({})
  const [cleaningOutliers, setCleaningOutliers] = useState({})
  const [cleaningDropColumns, setCleaningDropColumns] = useState([])
  const [cleaningSuggestions, setCleaningSuggestions] = useState(null)
  const [cleaningSuggestionsLoading, setCleaningSuggestionsLoading] = useState(false)
  const [cleaningDropDuplicates, setCleaningDropDuplicates] = useState(false)
  const [cleaningPreview, setCleaningPreview] = useState(null)
  const [cleaningResult, setCleaningResult] = useState(null)
  const [cleaningLoading, setCleaningLoading] = useState(false)
  const [cleaningError, setCleaningError] = useState('')
  const chartData = useMemo(
    () => distribution?.bins?.map((item) => ({
      name: item.label,
      count: item.count,
    })) || [],
    [distribution],
  )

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

  async function fetchDistribution(datasetId, column, bins = 10) {
    const requestId = ++distributionRequestRef.current

    if (!column) {
      setDistribution(null)
      setDistributionError('')
      setDistributionLoading(false)
      return
    }

    setDistributionLoading(true)
    setDistributionError('')

    try {
      const params = new URLSearchParams({ column, bins: String(bins) })
      const response = await fetch(
        API_BASE + '/datasets/' + encodeURIComponent(datasetId) +
        '/distribution?' + params.toString(),
      )
      const result = await response.json().catch(() => ({}))

      if (requestId !== distributionRequestRef.current) return

      if (!response.ok) {
        throw new Error(result.detail || 'Could not generate this chart.')
      }

      setDistribution(result)
    } catch (chartError) {
      if (requestId !== distributionRequestRef.current) return

      setDistribution(null)
      setDistributionError(
        chartError.message || 'Could not generate this chart.',
      )
    } finally {
      if (requestId === distributionRequestRef.current) {
        setDistributionLoading(false)
      }
    }
  }

  async function loadDataset(datasetInfo) {
    const requestId = ++datasetLoadRequestRef.current
    distributionRequestRef.current += 1

    const [summaryResponse, previewResponse] = await Promise.all([
      fetch(`${API_BASE}/datasets/${datasetInfo.dataset_id}/summary`),
      fetch(
        `${API_BASE}/datasets/${datasetInfo.dataset_id}/preview?limit=${PREVIEW_PAGE_SIZE}&offset=0`,
      ),
    ])

    if (!summaryResponse.ok || !previewResponse.ok) {
      throw new Error('The dataset was uploaded, but its analysis could not be loaded.')
    }

    const [summaryData, previewData] = await Promise.all([
      summaryResponse.json(),
      previewResponse.json(),
    ])

    if (requestId !== datasetLoadRequestRef.current) return

    setDataset(datasetInfo)
    setSummary(summaryData)
    setPreview(previewData)
    setPreviewPage(0)

    setCleaningSuggestions(null)
    setCleaningSuggestionsLoading(true)
    setCleaningMissing({})
    setCleaningTypes({})
    setCleaningOutliers({})
    setCleaningDropColumns([])
    setCleaningDropDuplicates(false)
    setCleaningPreview(null)
    setCleaningError('')

    try {
      const suggestionsResponse = await fetch(
        `${API_BASE}/datasets/${datasetInfo.dataset_id}/clean/suggestions`,
      )
      const suggestionsData = await suggestionsResponse.json().catch(() => ({}))

      if (requestId !== datasetLoadRequestRef.current) return

      if (suggestionsResponse.ok) {
        setCleaningSuggestions(suggestionsData)
      }
    } catch {
      if (requestId === datasetLoadRequestRef.current) {
        setCleaningSuggestions(null)
      }
    } finally {
      if (requestId === datasetLoadRequestRef.current) {
        setCleaningSuggestionsLoading(false)
      }
    }

    if (requestId !== datasetLoadRequestRef.current) return

    const firstNumericColumn = summaryData.numeric_columns?.[0] || ''
    setDistributionColumn(firstNumericColumn)
    setDistributionBins(10)
    await fetchDistribution(datasetInfo.dataset_id, firstNumericColumn, 10)
    if (requestId !== datasetLoadRequestRef.current) return

    setTargetColumn(summaryData.column_names?.at(-1) || '')
    setTrainingTask('auto')
    setModelResult(null)
    setTrainingError('')
    setPredictionValues({})
    setPredictionResult(null)
    setPredictionError('')
    setSearch('')

    setEdaReport(null)
    setEdaError('')
    setEdaLoading(true)

    try {
      const edaResponse = await fetch(
        `${API_BASE}/datasets/${datasetInfo.dataset_id}/eda`,
      )
      const edaData = await edaResponse.json().catch(() => ({}))

      if (requestId !== datasetLoadRequestRef.current) return

      if (!edaResponse.ok) {
        throw new Error(edaData.detail || 'Automated analysis could not be loaded.')
      }

      setEdaReport(edaData)

      const recommendedTarget =
        edaData.columns?.find(
          (column) =>
            column.numeric &&
            String(column.dtype).startsWith('float'),
        )?.name ||
        edaData.columns?.find(
          (column) =>
            column.categorical &&
            column.unique_values >= 2 &&
            column.categorical.top_values?.length >= 2 &&
            column.categorical.top_values.every((item) => item.count >= 2),
        )?.name ||
        summaryData.column_names?.at(-1) ||
        ''

      setTargetColumn(recommendedTarget)
    } catch (edaLoadError) {
      if (requestId === datasetLoadRequestRef.current) {
        setEdaError(
          edaLoadError.message || 'Could not load automated data analysis.',
        )
      }
    } finally {
      if (requestId === datasetLoadRequestRef.current) {
        setEdaLoading(false)
      }
    }
  }

  async function loadPreviewPage(page) {
    if (!dataset || !preview) return

    const totalPages = Math.max(
      1,
      Math.ceil(preview.total_rows / PREVIEW_PAGE_SIZE),
    )
    const safePage = Math.min(Math.max(page, 0), totalPages - 1)

    if (safePage === previewPage) return

    try {
      const offset = safePage * PREVIEW_PAGE_SIZE
      const response = await fetch(
        `${API_BASE}/datasets/${dataset.dataset_id}/preview?limit=${PREVIEW_PAGE_SIZE}&offset=${offset}`,
      )
      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Could not load this preview page.')
      }

      setPreview(result)
      setPreviewPage(safePage)
      setSearch('')
      setError('')
    } catch (pageError) {
      setError(pageError.message || 'Could not load the requested page.')
    }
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

  function buildCleaningPayload() {
    const missing_values = Object.entries(cleaningMissing)
      .filter(([, config]) => config.strategy && config.strategy !== 'none')
      .map(([column, config]) => ({
        column,
        strategy: config.strategy,
        ...(config.strategy === 'constant'
          ? { value: config.value ?? '' }
          : {}),
      }))

    const type_conversions = Object.entries(cleaningTypes)
      .filter(([, dtype]) => dtype && dtype !== 'none')
      .map(([column, dtype]) => ({ column, dtype }))

    const outlier_operations = Object.entries(cleaningOutliers)
      .filter(([, strategy]) => strategy && strategy !== 'none')
      .map(([column, strategy]) => ({ column, strategy }))

    return {
      missing_values,
      type_conversions,
      outlier_operations,
      drop_columns: cleaningDropColumns,
      drop_duplicates: cleaningDropDuplicates,
    }
  }

  function updateCleaningMissing(column, field, value) {
    setCleaningMissing((current) => ({
      ...current,
      [column]: {
        ...current[column],
        [field]: value,
      },
    }))
    setCleaningPreview(null)
    setCleaningError('')
  }

  function updateCleaningType(column, value) {
    setCleaningTypes((current) => ({
      ...current,
      [column]: value,
    }))
    setCleaningPreview(null)
    setCleaningError('')
  }

  function updateCleaningOutlier(column, value) {
    setCleaningOutliers((current) => ({
      ...current,
      [column]: value,
    }))
    setCleaningPreview(null)
    setCleaningError('')
  }

  function updateCleaningDropColumn(column, checked) {
    setCleaningDropColumns((current) =>
      checked
        ? [...new Set([...current, column])]
        : current.filter((item) => item !== column),
    )
    setCleaningPreview(null)
    setCleaningError('')
  }

  function applyCleaningSuggestions() {
    if (!cleaningSuggestions?.suggestions?.length) return

    const suggestedMissing = {}
    const suggestedOutliers = {}
    const suggestedDropColumns = []

    cleaningSuggestions.suggestions.forEach((item) => {
      if (item.suggested_missing_strategy === 'drop_column') {
        suggestedDropColumns.push(item.column)
      } else if (
        item.suggested_missing_strategy &&
        item.suggested_missing_strategy !== 'none'
      ) {
        suggestedMissing[item.column] = {
          strategy: item.suggested_missing_strategy,
        }
      }

      if (
        item.suggested_outlier_strategy &&
        item.suggested_outlier_strategy !== 'none'
      ) {
        suggestedOutliers[item.column] = item.suggested_outlier_strategy
      }
    })

    setCleaningMissing((current) => ({
      ...current,
      ...suggestedMissing,
    }))
    setCleaningOutliers((current) => ({
      ...current,
      ...suggestedOutliers,
    }))
    setCleaningDropColumns((current) =>
      [...new Set([...current, ...suggestedDropColumns])],
    )
    setCleaningPreview(null)
    setCleaningError('')
  }

  async function handleCleaningPreview() {
    if (!dataset) return

    const operations = buildCleaningPayload()

    if (
      !operations.drop_duplicates &&
      operations.missing_values.length === 0 &&
      operations.type_conversions.length === 0 &&
      operations.outlier_operations.length === 0 &&
      operations.drop_columns.length === 0
    ) {
      setCleaningError('Choose at least one cleaning operation first.')
      setCleaningPreview(null)
      return
    }

    setCleaningLoading(true)
    setCleaningError('')
    setCleaningPreview(null)

    try {
      const response = await fetch(
        `${API_BASE}/datasets/${dataset.dataset_id}/clean/preview`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(operations),
        },
      )

      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Could not preview these changes.')
      }

      setCleaningPreview(result)
    } catch (previewError) {
      setCleaningError(
        previewError.message || 'Could not preview cleaning operations.',
      )
    } finally {
      setCleaningLoading(false)
    }
  }

  async function handleApplyCleaning() {
    if (!dataset || !cleaningPreview) return

    setCleaningLoading(true)
    setCleaningError('')

    try {
      const response = await fetch(
        `${API_BASE}/datasets/${dataset.dataset_id}/clean`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(buildCleaningPayload()),
        },
      )

      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Could not create the cleaned dataset.')
      }

      setCleaningResult(result)
      setCleaningPreview(null)

      await loadDataset(result)
    } catch (applyError) {
      setCleaningError(
        applyError.message || 'Could not apply the cleaning operations.',
      )
    } finally {
      setCleaningLoading(false)
    }
  }
  async function handleTrainModel() {
    if (!dataset || !targetColumn) return

    setTraining(true)
    setTrainingError('')
    setPredictionError('')
    setPredictionResult(null)
    setModelResult(null)

    try {
      const response = await fetch(
        `${API_BASE}/datasets/${dataset.dataset_id}/train`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            target_column: targetColumn,
            task: trainingTask,
          }),
        },
      )

      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Model training failed.')
      }

      setModelResult(result)
      setPredictionValues(
        Object.fromEntries(
          (result.feature_columns || []).map((column) => [column, '']),
        ),
      )
    } catch (trainError) {
      setTrainingError(
        trainError.message || 'Could not train the model. Please try again.',
      )
    } finally {
      setTraining(false)
    }
  }

  async function handlePredict() {
    if (!modelResult) return

    setPredicting(true)
    setPredictionError('')
    setPredictionResult(null)

    try {
      const row = {}

      for (const column of modelResult.feature_columns) {
        const rawValue = predictionValues[column] ?? ''

        if (rawValue === '') {
          row[column] = null
        } else if (summary.numeric_columns.includes(column)) {
          const numericValue = Number(rawValue)

          if (!Number.isFinite(numericValue)) {
            throw new Error(`Enter a valid number for ${column}.`)
          }

          row[column] = numericValue
        } else {
          row[column] = String(rawValue)
        }
      }

      const response = await fetch(
        `${API_BASE}/models/${modelResult.model_id}/predict`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ rows: [row] }),
        },
      )

      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Prediction failed.')
      }

      setPredictionResult({ ...result, input: row, target_column: modelResult.target_column })
    } catch (predictError) {
      setPredictionError(
        predictError.message || 'Could not generate a prediction.',
      )
    } finally {
      setPredicting(false)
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
    datasetLoadRequestRef.current += 1
    distributionRequestRef.current += 1

    setDataset(null)
    setSummary(null)
    setPreview(null)
    setDistribution(null)
    setDistributionColumn('')
    setDistributionBins(10)
    setDistributionError('')
    setDistributionLoading(false)
    setEdaReport(null)
    setEdaLoading(false)
    setEdaError('')
    setTargetColumn('')
    setModelResult(null)
    setTrainingError('')
    setPredictionValues({})
    setPredictionResult(null)
    setPredictionError('')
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

              <section className="content-card cleaning-studio-card">
                <div className="card-heading">
                  <div>
                    <h3><Sparkles size={19} /> Data Cleaning Studio</h3>
                    <p>Prepare a clean copy without changing your original dataset.</p>
                  </div>
                  <span className="chart-badge">DATA PREPARATION</span>
                </div>

                <div className="cleaning-info">
                  <Database size={17} />
                  <span>
                    Original dataset: <strong>{dataset.filename}</strong>.
                    Cleaning creates a separate downloadable file.
                  </span>
                </div>

                <div className="cleaning-suggestion-panel">
                  <div className="cleaning-suggestion-copy">
                    <strong><Sparkles size={15} /> Intelligent cleaning suggestions</strong>
                    <span>
                      Recommendations are based on missing values, column types,
                      and detected numeric outliers.
                    </span>
                    {cleaningSuggestions && (
                      <small>
                        {cleaningSuggestions.total_missing_values ?? 0} missing
                        values detected across {cleaningSuggestions.suggestions?.length ?? 0} columns.
                      </small>
                    )}
                  </div>
                  <button
                    className="secondary-button"
                    onClick={applyCleaningSuggestions}
                    disabled={
                      cleaningLoading ||
                      cleaningSuggestionsLoading ||
                      !cleaningSuggestions?.suggestions?.length
                    }
                  >
                    {cleaningSuggestionsLoading
                      ? <LoaderCircle className="spin" size={15} />
                      : <Sparkles size={15} />}
                    {cleaningSuggestionsLoading
                      ? 'Analysing...'
                      : 'Apply suggestions'}
                  </button>
                </div>

                <div className="cleaning-columns">
                  {summary.column_names.map((column) => (
                    <div className="cleaning-column-row" key={column}>
                      <div className="cleaning-column-name">
                        <strong>{column}</strong>
                        <span>{summary.numeric_columns.includes(column) ? 'Numeric column' : 'Other column'}</span>
                        {cleaningSuggestions?.suggestions
                          ?.filter((item) => item.column === column)
                          .map((item) => (
                            <small className="cleaning-suggestion-note" key={item.column}>
                              {item.reason}
                              {item.outlier_count > 0
                                ? ` ${item.outlier_count} outliers detected.`
                                : ''}
                            </small>
                          ))}
                      </div>

                      <label className="cleaning-field">
                        <span>Missing values</span>
                        <select
                          value={cleaningMissing[column]?.strategy || 'none'}
                          onChange={(event) =>
                            updateCleaningMissing(column, 'strategy', event.target.value)
                          }
                          disabled={cleaningLoading}
                        >
                          <option value="none">No change</option>
                          <option value="mean" disabled={!summary.numeric_columns.includes(column)}>Fill with mean</option>
                          <option value="median" disabled={!summary.numeric_columns.includes(column)}>Fill with median</option>
                          <option value="mode">Fill with mode</option>
                          <option value="constant">Custom value</option>
                          <option value="drop_rows">Drop rows with missing values</option>
                        </select>
                      </label>

                      <label className="cleaning-field">
                        <span>Convert data type</span>
                        <select
                          value={cleaningTypes[column] || 'none'}
                          onChange={(event) => updateCleaningType(column, event.target.value)}
                          disabled={cleaningLoading}
                        >
                          <option value="none">Keep current type</option>
                          <option value="string">Text</option>
                          <option value="integer">Integer</option>
                          <option value="float">Decimal number</option>
                          <option value="datetime">Date / time</option>
                          <option value="boolean">Boolean (true / false)</option>
                        </select>
                      </label>

                      <label className="cleaning-field">
                        <span>Outlier handling</span>
                        <select
                          value={cleaningOutliers[column] || 'none'}
                          onChange={(event) =>
                            updateCleaningOutlier(column, event.target.value)
                          }
                          disabled={
                            cleaningLoading ||
                            !summary.numeric_columns.includes(column)
                          }
                        >
                          <option value="none">Keep outliers</option>
                          <option value="cap">Cap extreme values (IQR)</option>
                          <option value="remove_rows">Remove affected rows</option>
                        </select>
                      </label>

                      <label className="cleaning-remove-column-option">
                        <input
                          type="checkbox"
                          checked={cleaningDropColumns.includes(column)}
                          onChange={(event) =>
                            updateCleaningDropColumn(column, event.target.checked)
                          }
                          disabled={cleaningLoading}
                        />
                        <span>Remove column</span>
                      </label>

                      {cleaningMissing[column]?.strategy === 'constant' && (
                        <label className="cleaning-field cleaning-constant-field">
                          <span>Replacement value</span>
                          <input
                            type="text"
                            value={cleaningMissing[column]?.value ?? ''}
                            placeholder="Enter replacement value"
                            onChange={(event) =>
                              updateCleaningMissing(column, 'value', event.target.value)
                            }
                            disabled={cleaningLoading}
                          />
                        </label>
                      )}
                    </div>
                  ))}
                </div>

                <label className="cleaning-duplicate-option">
                  <input
                    type="checkbox"
                    checked={cleaningDropDuplicates}
                    onChange={(event) => {
                      setCleaningDropDuplicates(event.target.checked)
                      setCleaningPreview(null)
                      setCleaningError('')
                    }}
                    disabled={cleaningLoading}
                  />
                  <span>
                    <strong>Remove duplicate rows</strong>
                    <small>Keep the first occurrence of each duplicate row.</small>
                  </span>
                </label>

                {cleaningError && (
                  <div className="ml-message ml-error" role="alert">
                    <AlertCircle size={17} />
                    <span>{cleaningError}</span>
                  </div>
                )}

                <div className="cleaning-actions">
                  <button
                    className="secondary-button cleaning-preview-button"
                    onClick={handleCleaningPreview}
                    disabled={cleaningLoading}
                  >
                    {cleaningLoading
                      ? <LoaderCircle className="spin" size={16} />
                      : <BarChart3 size={16} />}
                    {cleaningLoading ? 'Processing...' : 'Preview changes'}
                  </button>

                  <button
                    className="primary-button"
                    onClick={handleApplyCleaning}
                    disabled={cleaningLoading || !cleaningPreview}
                  >
                    {cleaningLoading
                      ? <LoaderCircle className="spin" size={16} />
                      : <CheckCircle2 size={16} />}
                    Apply and create cleaned copy
                  </button>
                </div>

                {cleaningPreview && (
                  <div className="cleaning-preview-panel">
                    <div className="cleaning-preview-heading">
                      <div>
                        <h4>Cleaning preview</h4>
                        <p>Review the estimated changes before applying them.</p>
                      </div>
                      <span className="chart-badge">PREVIEW</span>
                    </div>

                    <div className="cleaning-metrics">
                      <div>
                        <span>Rows</span>
                        <strong>{cleaningPreview.before?.rows ?? 0} → {cleaningPreview.after?.rows ?? 0}</strong>
                      </div>
                      <div>
                        <span>Missing values</span>
                        <strong>{cleaningPreview.before?.missing_values ?? 0} → {cleaningPreview.after?.missing_values ?? 0}</strong>
                      </div>
                      <div>
                        <span>Duplicate rows</span>
                        <strong>{cleaningPreview.before?.duplicate_rows ?? 0} → {cleaningPreview.after?.duplicate_rows ?? 0}</strong>
                      </div>
                      <div>
                        <span>Outlier values</span>
                        <strong>{cleaningPreview.before?.outlier_values ?? 0} → {cleaningPreview.after?.outlier_values ?? 0}</strong>
                      </div>
                    </div>

                    {cleaningPreview.preview?.rows?.length > 0 && (
                      <div className="cleaning-table-wrap">
                        <table className="cleaning-table">
                          <thead>
                            <tr>
                              {cleaningPreview.preview.columns.map((column) => (
                                <th key={column}>{column}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {cleaningPreview.preview.rows.map((row, index) => (
                              <tr key={index}>
                                {cleaningPreview.preview.columns.map((column) => (
                                  <td key={column}>
                                    {row[column] === null || row[column] === ''
                                      ? '—'
                                      : String(row[column])}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )}

                {cleaningResult && dataset.dataset_id === cleaningResult.dataset_id && (
                  <div className="cleaning-result-panel">
                    <div>
                      <CheckCircle2 size={19} />
                      <div>
                        <strong>Cleaned dataset created successfully</strong>
                        <span>{cleaningResult.filename} · {cleaningResult.rows} rows · {cleaningResult.columns} columns</span>
                      </div>
                    </div>
                    <a
                      className="primary-button cleaning-download-button"
                      href={API_BASE + cleaningResult.download_url}
                      download
                    >
                      <Download size={16} />
                      Download cleaned file
                    </a>
                  </div>
                )}
              </section>
              <section className="content-card ml-studio-card">
                <div className="card-heading">
                  <div>
                    <h3><BrainCircuit size={19} /> Machine learning studio</h3>
                    <p>Train a model and generate predictions from your dataset</p>
                  </div>
                  <span className="chart-badge">ML STUDIO</span>
                </div>

                <div className="ml-training-controls">
                  <label className="ml-field">
                    <span>What should the model predict?</span>
                    <small className="ml-field-help">Choose the column you want INSIGHT-AI to estimate.</small>
                    <select
                      value={targetColumn}
                      onChange={(event) => {
                        setTargetColumn(event.target.value)
                        setModelResult(null)
                        setPredictionResult(null)
                      }}
                      disabled={training}
                    >
                      {summary.column_names.map((column) => (
                        <option key={column} value={column}>{column}</option>
                      ))}
                    </select>
                  </label>

                  <label className="ml-field">
                    <span>How should it make predictions?</span>
                    <small className="ml-field-help">Automatic detection is recommended if you are unsure.</small>
                    <select
                      value={trainingTask}
                      onChange={(event) => {
                        setTrainingTask(event.target.value)
                        setModelResult(null)
                        setPredictionResult(null)
                      }}
                      disabled={training}
                    >
                      <option value="auto">Automatic detection</option>
                      <option value="classification">Classification</option>
                      <option value="regression">Regression</option>
                    </select>
                  </label>

                  <button
                    className="primary-button ml-train-button"
                    onClick={handleTrainModel}
                    disabled={training || !targetColumn}
                  >
                    {training
                      ? <LoaderCircle className="spin" size={17} />
                      : <Play size={17} />}
                    {training ? 'Training model...' : 'Start training'}
                  </button>
                </div>

                {(() => {
                  const targetInfo = edaReport?.columns?.find(
                    (column) => column.name === targetColumn,
                  )
                  const targetDtype = String(targetInfo?.dtype || '').toLowerCase()
                  const isIntegerTarget =
                    targetDtype.startsWith('int') ||
                    targetDtype.startsWith('uint')
                  const detectedTask = targetInfo
                    ? (
                        !targetInfo.numeric ||
                        targetDtype === 'bool' ||
                        targetDtype === 'boolean' ||
                        (isIntegerTarget && targetInfo.unique_values <= 10)
                      )
                      ? 'classification'
                      : 'regression'
                    : null
                  const recommendedTask =
                    trainingTask === 'auto' ? detectedTask : trainingTask

                  const taskTitle = recommendedTask === 'classification'
                    ? 'Recommended task: Classification'
                    : recommendedTask === 'regression'
                      ? 'Recommended task: Regression'
                      : 'Task type will be detected during training'

                  const taskDescription = recommendedTask === 'classification'
                    ? 'Classification predicts a category or label, such as a city, type, or yes/no result.'
                    : recommendedTask === 'regression'
                      ? 'Regression predicts a numeric value, such as an age, salary, score, or price.'
                      : 'Automatic detection will inspect your selected target column before training.'

                  return (
                    <div className="ml-recommendation" aria-live="polite">
                      <div className="ml-recommendation-icon">
                        <BrainCircuit size={18} />
                      </div>
                      <div className="ml-recommendation-content">
                        <div className="ml-recommendation-heading">
                          <strong>{taskTitle}</strong>
                          <span>MODEL RECOMMENDATION</span>
                        </div>
                        <p>{taskDescription}</p>
                        <small>
                          <strong>Model: Random Forest.</strong>{' '}
                          It combines multiple decision trees to learn patterns.
                          It is a useful starting model for both task types and
                          works with numeric and categorical features after preprocessing.
                        </small>
                      </div>
                    </div>
                  )
                })()}
                {trainingError && (
                  <div className="ml-message ml-error" role="alert">
                    <AlertCircle size={17} />
                    <span>{trainingError}</span>
                  </div>
                )}

                {modelResult && (
                  <div className="ml-results">
                    <div className="ml-result-heading">
                      <div>
                        <span className="ml-success-label">
                          <CheckCircle2 size={15} /> Training completed
                        </span>
                        <h4>{modelResult.task === 'classification' ? 'Classification model' : 'Regression model'}</h4>
                        <p>Predicting <strong>{modelResult.target_column}</strong></p>
                      </div>
                      <span className="ml-model-id" title={modelResult.model_id}>
                        MODEL {modelResult.model_id.slice(0, 8)}
                      </span>
                    </div>

                    <div className="ml-simple-summary">
                      <div className="ml-simple-summary-copy">
                        <span className="ml-summary-eyebrow">MODEL PERFORMANCE</span>
                        {modelResult.task === 'regression' ? (
                          <>
                            <strong>
                              {Number(modelResult.metrics?.r2) < 0
                                ? 'Needs improvement'
                                : 'Performance measured'}
                            </strong>
                            <p>
                              {Number(modelResult.metrics?.r2) < 0
                                ? 'On this test split, the model performed worse than simply predicting the average target value.'
                                : 'The model has been evaluated on unseen test rows. Check the detailed metrics to understand its prediction errors.'}
                            </p>
                          </>
                        ) : (
                          <>
                            <strong>Classification results are ready</strong>
                            <p>
                              The model was evaluated using accuracy and weighted F1 on unseen test rows.
                            </p>
                          </>
                        )}
                      </div>

                      <div className="ml-summary-score">
                        <span>{modelResult.task === 'classification' ? 'Accuracy' : 'R² score'}</span>
                        <strong>
                          {modelResult.task === 'classification'
                            ? `${(Number(modelResult.metrics?.accuracy || 0) * 100).toFixed(1)}%`
                            : Number(modelResult.metrics?.r2).toFixed(3)}
                        </strong>
                      </div>
                    </div>

                    {modelResult.testing_rows < 10 && (
                      <div className="ml-small-test-warning" role="note">
                        <AlertCircle size={17} />
                        <span>
                          <strong>Limited test data:</strong> Only {modelResult.testing_rows} rows were used to evaluate this model. Treat these results as an initial experiment, not a reliable measure of real-world performance.
                        </span>
                      </div>
                    )}

                    <section className="ml-metric-guide" aria-label="Model reliability">
  <div className="ml-metric-guide-heading">
    <h5>How reliable is this evaluation?</h5>
    <p>These checks describe the test data and compare your model with a simple baseline. They do not guarantee future performance.</p>
  </div>

  <div className="ml-metric-guide-grid">
    <article className="ml-metric-guide-card">
      <div className="ml-metric-guide-topline">
        <strong>Test sample size</strong>
        <span>Evaluation data</span>
      </div>
      <strong className="ml-metric-guide-value">
        {modelResult.evaluation?.sample_size === 'limited'
          ? 'Limited'
          : modelResult.evaluation?.sample_size === 'small'
            ? 'Small'
            : 'Larger'}
      </strong>
      <p>
        {modelResult.evaluation?.evaluation_rows} unseen rows were tested.
        They represent {modelResult.evaluation?.evaluation_coverage}% of the usable dataset.
        {modelResult.evaluation?.sample_size !== 'larger'
          ? ' More test examples can provide a more stable performance estimate.'
          : ' A larger sample is helpful, but it must also represent real-world data.'}
      </p>
    </article>

    <article className="ml-metric-guide-card">
      <div className="ml-metric-guide-topline">
        <strong>Baseline comparison</strong>
        <span>Same test rows</span>
      </div>
      <strong className="ml-metric-guide-value">
        {modelResult.evaluation?.beats_baseline
          ? 'Above baseline'
          : 'Did not beat baseline'}
      </strong>
      <p>
        {modelResult.task === 'classification'
          ? `A simple majority-class predictor scored ${(Number(modelResult.evaluation?.baseline_value ?? 0) * 100).toFixed(1)}% accuracy. Your model scored ${(Number(modelResult.evaluation?.model_value ?? 0) * 100).toFixed(1)}%.`
          : `A predictor using the training-set average had an MAE of ${Number(modelResult.evaluation?.baseline_value ?? 0).toFixed(3)}. Your model's MAE is ${Number(modelResult.evaluation?.model_value ?? 0).toFixed(3)}. Lower is better.`}
      </p>
    </article>

    {modelResult.task === 'classification' && (
      <article className="ml-metric-guide-card">
        <div className="ml-metric-guide-topline">
          <strong>Test-set class balance</strong>
          <span>Actual test rows</span>
        </div>
        <div className="ml-metric-guide-value">
          {modelResult.evaluation?.minority_class_share}%
        </div>
        <p>Smallest class share in the test set.</p>
        {modelResult.evaluation?.class_distribution?.map((item) => (
          <p key={item.label}>
            <strong>{item.label}:</strong> {item.count} rows ({item.percentage}%)
          </p>
        ))}
        {modelResult.evaluation?.class_imbalance_warning && (
          <p>
            <strong>Imbalance warning:</strong> One class represents less than
            10% of test rows. Accuracy may hide weak performance for that class.
          </p>
        )}
      </article>
    )}
  </div>
</section>
<section className="ml-metric-guide" aria-label="Metric explanations">
                      <div className="ml-metric-guide-heading">
                        <h5>Understand your model's performance</h5>
                        <p>These scores explain how the model performed on unseen test data.</p>
                      </div>

                      {modelResult.task === 'classification' ? (
                        <div className="ml-metric-guide-grid">
                          <article className="ml-metric-guide-card">
                            <div className="ml-metric-guide-topline">
                              <strong>Accuracy</strong>
                              <span>Higher is better</span>
                            </div>
                            <strong className="ml-metric-guide-value">
                              {(Number(modelResult.metrics?.accuracy ?? 0) * 100).toFixed(1)}%
                            </strong>
                            <p>
                              The percentage of test predictions the model got correct.
                              A high score is useful, but accuracy can hide poor results
                              for rare categories when the dataset is imbalanced.
                            </p>
                          </article>

                          <article className="ml-metric-guide-card">
                            <div className="ml-metric-guide-topline">
                              <strong>Weighted F1-score</strong>
                              <span>Higher is better</span>
                            </div>
                            <strong className="ml-metric-guide-value">
                              {(Number(modelResult.metrics?.f1_weighted ?? 0) * 100).toFixed(1)}%
                            </strong>
                            <p>
                              Combines precision and recall for each category, giving
                              more weight to categories with more test examples.
                              It provides a broader view than accuracy alone.
                            </p>
                          </article>
                        </div>
                      ) : (
                        <div className="ml-metric-guide-grid">
                          <article className="ml-metric-guide-card">
                            <div className="ml-metric-guide-topline">
                              <strong>MAE</strong>
                              <span>Lower is better</span>
                            </div>
                            <strong className="ml-metric-guide-value">
                              {Number(modelResult.metrics?.mae ?? 0).toFixed(3)}
                            </strong>
                            <p>
                              Mean Absolute Error shows the average size of prediction
                              errors. It is measured in the same units as your target column.
                            </p>
                          </article>

                          <article className="ml-metric-guide-card">
                            <div className="ml-metric-guide-topline">
                              <strong>RMSE</strong>
                              <span>Lower is better</span>
                            </div>
                            <strong className="ml-metric-guide-value">
                              {Number(modelResult.metrics?.rmse ?? 0).toFixed(3)}
                            </strong>
                            <p>
                              Root Mean Squared Error also measures prediction errors,
                              but penalizes larger mistakes more strongly. It uses the
                              same units as your target column.
                            </p>
                          </article>

                          <article className="ml-metric-guide-card">
                            <div className="ml-metric-guide-topline">
                              <strong>R² score</strong>
                              <span>Closer to 1 is better</span>
                            </div>
                            <strong className="ml-metric-guide-value">
                              {Number(modelResult.metrics?.r2 ?? 0).toFixed(3)}
                            </strong>
                            <p>
                              Shows how much variation in the target the model explains.
                              A score of 0 matches the average-value baseline; a negative
                              score means the model performed worse than that baseline.
                            </p>
                          </article>
                        </div>
                      )}
                    </section>
                    <details className="ml-advanced-metrics">
                      <summary>View technical metrics</summary>
                      <div className="ml-metrics-grid">
                        {Object.entries(modelResult.metrics || {}).map(([metric, value]) => (
                          <div className="ml-metric" key={metric}>
                            <span>{metric.replaceAll('_', ' ')}</span>
                            <strong>{Number(value).toFixed(4)}</strong>
                          </div>
                        ))}
                      </div>
                    </details>

                    <div className="ml-row-summary">
                      <span>Training rows <strong>{modelResult.training_rows.toLocaleString()}</strong></span>
                      <span>Testing rows <strong>{modelResult.testing_rows.toLocaleString()}</strong></span>
                      <span>Features <strong>{modelResult.feature_columns.length}</strong></span>
                    </div>

                    {modelResult.classes?.length > 0 && (
                      <div className="ml-classes">
                        <span>Target classes</span>
                        <div>
                          {modelResult.classes.map((item) => (
                            <span className="ml-class-tag" key={item}>{item}</span>
                          ))}
                        </div>
                      </div>
                    )}

                    <div className="ml-prediction-panel">
                      <div className="ml-prediction-heading">
                        <div>
                          <h4>Make a prediction</h4>
                          <p>Enter the details below for one new record. INSIGHT-AI will estimate {modelResult.target_column}.</p>
                        </div>
                        <Send size={18} />
                      </div>

                      {modelResult.feature_columns.length > 0 ? (
                        <>
                        <div className="ml-prediction-progress">
                          <div className="ml-prediction-progress-copy">
                            <span>Input completion</span>
                            <strong>
                              {modelResult.feature_columns.filter(
                                (column) => String(predictionValues[column] ?? '').trim() !== '',
                              ).length}
                              {' / '}
                              {modelResult.feature_columns.length} fields filled
                            </strong>
                          </div>
                          <div
                            className="ml-prediction-progress-track"
                            role="progressbar"
                            aria-label="Prediction input completion"
                            aria-valuemin={0}
                            aria-valuemax={modelResult.feature_columns.length}
                            aria-valuenow={modelResult.feature_columns.filter(
                              (column) => String(predictionValues[column] ?? '').trim() !== '',
                            ).length}
                          >
                            <div
                              className="ml-prediction-progress-fill"
                              style={{
                                width: `${(modelResult.feature_columns.filter(
                                  (column) => String(predictionValues[column] ?? '').trim() !== '',
                                ).length / modelResult.feature_columns.length) * 100}%`,
                              }}
                            />
                          </div>
                          <small>Fields left blank will be sent as missing values.</small>
                        </div>
                        <div className="ml-prediction-fields">
                          {modelResult.feature_columns.map((column) => (
                            <label className="ml-field" key={column}>
                              <span>{column}</span>
                              <small className="ml-field-help">
                                {summary.numeric_columns.includes(column) ? 'Number' : 'Text'}
                                {' · Optional'}
                              </small>
                              <input
                                type={summary.numeric_columns.includes(column) ? 'number' : 'text'}
                                step={summary.numeric_columns.includes(column) ? 'any' : undefined}
                                value={predictionValues[column] ?? ''}
                                onChange={(event) => {
                                  setPredictionValues((current) => ({
                                    ...current,
                                    [column]: event.target.value,
                                  }))
                                  setPredictionResult(null)
                                }}
                                placeholder={`Enter ${column}`}
                                disabled={predicting}
                              />
                            </label>
                          ))}
                        </div>
                      </>
                      ) : (
                        <p className="ml-empty">This model has no available feature fields.</p>
                      )}

                      {predictionError && (
                        <div className="ml-message ml-error" role="alert">
                          <AlertCircle size={17} />
                          <span>{predictionError}</span>
                        </div>
                      )}

                      <button
                        className="primary-button ml-predict-button"
                        onClick={handlePredict}
                        disabled={predicting || modelResult.feature_columns.length === 0}
                      >
                        {predicting
                          ? <LoaderCircle className="spin" size={17} />
                          : <Sparkles size={17} />}
                        {predicting ? 'Generating prediction...' : 'Generate prediction'}
                      </button>

                      {predictionResult && (
                        <div className="ml-prediction-result" role="status">
                          <div className="ml-prediction-result-heading">
                            <span><CheckCircle2 size={16} /> Prediction generated</span>
                            <small>
                              {predictionResult.task === 'classification' ? 'Classification' : 'Regression'}
                              {' · Target: '}
                              {predictionResult.target_column || modelResult.target_column}
                            </small>
                          </div>

                          <strong>
                            {typeof predictionResult.predictions?.[0] === 'number'
                              ? predictionResult.predictions[0].toLocaleString(undefined, { maximumFractionDigits: 4 })
                              : String(predictionResult.predictions?.[0] ?? 'No result')}
                          </strong>

                          <small>
                            {predictionResult.count ?? predictionResult.predictions?.length ?? 0}{' '}
                            {(predictionResult.count ?? predictionResult.predictions?.length ?? 0) === 1
                              ? 'prediction generated'
                              : 'predictions generated'}
                          </small>

                          {Object.keys(predictionResult.input || {}).length > 0 && (
                            <div className="ml-prediction-inputs">
                              <span>Input values used</span>
                              <dl>
                                {Object.entries(predictionResult.input).map(([column, value]) => (
                                  <div className="ml-prediction-input" key={column}>
                                    <dt>{column}</dt>
                                    <dd>{value === null || value === '' ? 'Not provided' : String(value)}</dd>
                                  </div>
                                ))}
                              </dl>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                )}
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

              <section className="content-card eda-panel">
                <div className="card-heading">
                  <div>
                    <h3><Sparkles size={19} /> Automated exploratory data analysis</h3>
                    <p>Statistical summaries, relationships, and data-quality findings</p>
                  </div>
                  <span className="chart-badge">AUTO EDA</span>
                </div>

                {edaLoading && (
                  <div className="eda-message">
                    <LoaderCircle className="spin" size={18} />
                    <span>Analysing your dataset...</span>
                  </div>
                )}

                {edaError && (
                  <div className="eda-message eda-error" role="alert">
                    <AlertCircle size={17} />
                    <span>{edaError}</span>
                  </div>
                )}

                {edaReport && (
                  <>
                    <div className="eda-overview-grid">
                      <div className="eda-stat">
                        <span>Missing data</span>
                        <strong>{Number(edaReport.overview.missing_percentage || 0).toFixed(2)}%</strong>
                        <small>{edaReport.overview.total_missing_values} empty cells</small>
                      </div>
                      <div className="eda-stat">
                        <span>Duplicate rows</span>
                        <strong>{edaReport.overview.duplicate_rows.toLocaleString()}</strong>
                        <small>{Number(edaReport.overview.duplicate_percentage || 0).toFixed(2)}% of records</small>
                      </div>
                      <div className="eda-stat">
                        <span>Outliers detected</span>
                        <strong>{edaReport.overview.total_outliers.toLocaleString()}</strong>
                        <small>Across numeric columns</small>
                      </div>
                      <div className="eda-stat">
                        <span>Column types</span>
                        <strong>{edaReport.overview.numeric_columns} / {edaReport.overview.categorical_columns}</strong>
                        <small>Numeric / categorical</small>
                      </div>
                    </div>

                    <div className="eda-section">
                      <div className="eda-section-heading">
                        <h4>Automated insights</h4>
                        <span>{edaReport.insights.length} findings</span>
                      </div>

                      {edaReport.insights.length > 0 ? (
                        <div className="eda-insight-list">
                          {edaReport.insights.map((insight, index) => (
                            <div className="eda-insight" key={`${insight.type}-${index}`}>
                              <span className="eda-insight-type">{insight.type.replaceAll('_', ' ')}</span>
                              <div>
                                <strong>{insight.title}</strong>
                                <p>{insight.description}</p>
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <p className="eda-muted">No additional insights were generated.</p>
                      )}
                    </div>

                    <div className="eda-section">
                      <div className="eda-section-heading">
                        <h4>Column statistics</h4>
                        <span>{edaReport.columns.length} columns analysed</span>
                      </div>

                      <div className="eda-columns-grid">
                        {edaReport.columns.map((column) => (
                          <article className="eda-column-card" key={column.name}>
                            <div className="eda-column-heading">
                              <strong>{column.name}</strong>
                              <span>{column.dtype}</span>
                            </div>

                            <div className="eda-column-meta">
                              <span>{column.unique_values.toLocaleString()} unique values</span>
                              <span>{column.missing_count.toLocaleString()} missing ({Number(column.missing_percentage || 0).toFixed(1)}%)</span>
                            </div>

                            {column.numeric ? (
                              <div className="eda-stat-details">
                                <div><span>Mean</span><strong>{column.numeric.mean === null ? '?' : Number(column.numeric.mean).toFixed(3)}</strong></div>
                                <div><span>Median</span><strong>{column.numeric.median === null ? '?' : Number(column.numeric.median).toFixed(3)}</strong></div>
                                <div><span>Std. deviation</span><strong>{column.numeric.standard_deviation === null ? '?' : Number(column.numeric.standard_deviation).toFixed(3)}</strong></div>
                                <div><span>Minimum</span><strong>{column.numeric.minimum === null ? '?' : Number(column.numeric.minimum).toFixed(3)}</strong></div>
                                <div><span>Maximum</span><strong>{column.numeric.maximum === null ? '?' : Number(column.numeric.maximum).toFixed(3)}</strong></div>
                                <div><span>IQR</span><strong>{column.numeric.iqr === null ? '?' : Number(column.numeric.iqr).toFixed(3)}</strong></div>
                                <div><span>Outliers</span><strong>{column.numeric.outlier_count.toLocaleString()} ({Number(column.numeric.outlier_percentage || 0).toFixed(1)}%)</strong></div>
                              </div>
                            ) : (
                              <div className="eda-categories">
                                <span>Most frequent values</span>
                                {column.categorical?.top_values?.length ? (
                                  column.categorical.top_values.map((item, index) => (
                                    <div key={`${column.name}-${index}`}>
                                      <span>{String(item.value)}</span>
                                      <strong>{item.count.toLocaleString()}</strong>
                                    </div>
                                  ))
                                ) : (
                                  <p className="eda-muted">No category values available.</p>
                                )}
                              </div>
                            )}
                          </article>
                        ))}
                      </div>
                    </div>

                    <div className="eda-section">
                      <div className="eda-section-heading">
                        <h4>Strong correlations</h4>
                        <span>{edaReport.correlations.length} relationships</span>
                      </div>

                      {edaReport.correlations.length > 0 ? (
                        <div className="eda-correlations">
                          {edaReport.correlations.map((item, index) => (
                            <div className="eda-correlation" key={`${item.column_a}-${item.column_b}-${index}`}>
                              <div>
                                <strong>{item.column_a}</strong>
                                <span>with</span>
                                <strong>{item.column_b}</strong>
                              </div>
                              <span className="eda-correlation-value">
                                {Number(item.correlation).toFixed(3)}
                              </span>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <p className="eda-muted">No strong numeric correlations were detected.</p>
                      )}
                    </div>
                  </>
                )}
              </section>

              <section className="analysis-grid">
                <div className="content-card chart-card">
                  <div className="card-heading chart-card-heading">
                    <div>
                      <h3>Data distribution</h3>
                      <p>Histogram calculated from all dataset records</p>
                    </div>
                    <span className="chart-badge">FULL DATASET</span>
                  </div>

                  {summary.numeric_columns.length > 0 && (
                    <div className="chart-controls">
                      <label className="chart-control">
                        <span>Numeric column</span>
                        <select
                          value={distributionColumn}
                          onChange={(event) => {
                            const column = event.target.value
                            setDistributionColumn(column)
                            fetchDistribution(dataset.dataset_id, column, distributionBins)
                          }}
                          disabled={distributionLoading}
                        >
                          {summary.numeric_columns.map((column) => (
                            <option key={column} value={column}>{column}</option>
                          ))}
                        </select>
                      </label>
                      <label className="chart-control chart-bin-control">
                        <span>Histogram bins</span>
                        <select
                          value={distributionBins}
                          onChange={(event) => {
                            const bins = Number(event.target.value)
                            setDistributionBins(bins)
                            fetchDistribution(dataset.dataset_id, distributionColumn, bins)
                          }}
                          disabled={distributionLoading || !distributionColumn}
                        >
                          {[5, 8, 10, 15, 20, 30, 50].map((bins) => (
                            <option key={bins} value={bins}>{bins} bins</option>
                          ))}
                        </select>
                      </label>
                    </div>
                  )}

                  {distributionLoading ? (
                    <div className="empty-chart">
                      <LoaderCircle className="spin" size={25} />
                      <strong>Building histogram...</strong>
                      <span>Analysing every row in this dataset.</span>
                    </div>
                  ) : distributionError ? (
                    <div className="empty-chart" role="alert">
                      <AlertCircle size={25} />
                      <strong>Chart unavailable</strong>
                      <span>{distributionError}</span>
                    </div>
                  ) : chartData.length > 0 ? (
                    <>
                      <div className="chart-summary">
                        <span><strong>{distribution.valid_count.toLocaleString()}</strong> numeric values</span>
                        <span><strong>{distribution.missing_count.toLocaleString()}</strong> missing</span>
                        <span><strong>{distribution.excluded_count.toLocaleString()}</strong> non-finite</span>
                      </div>
                      <div className="chart-container">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={chartData} margin={{ top: 12, right: 8, left: -18, bottom: 0 }}>
                            <CartesianGrid stroke="#263343" strokeDasharray="3 5" vertical={false} />
                            <XAxis dataKey="name" tick={{ fill: '#8291a5', fontSize: 10 }} axisLine={false} tickLine={false} interval="preserveStartEnd" />
                            <YAxis allowDecimals={false} tick={{ fill: '#8291a5', fontSize: 11 }} axisLine={false} tickLine={false} />
                            <Tooltip
                              contentStyle={{ background: '#111d2b', border: '1px solid #2b3b4e', borderRadius: 10, color: '#f0f5fb' }}
                              cursor={{ fill: 'rgba(45, 212, 191, 0.07)' }}
                            />
                            <Bar dataKey="count" name="Records" fill="#36cdb5" radius={[5, 5, 0, 0]} maxBarSize={42} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </>
                  ) : (
                    <div className="empty-chart">
                      <BarChart3 size={28} />
                      <strong>{summary.numeric_columns.length ? 'No numeric values to chart' : 'No numeric columns found'}</strong>
                      <span>{summary.numeric_columns.length ? 'This column has no usable numeric values.' : 'Upload a dataset with numeric fields to see a distribution.'}</span>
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

                  {edaReport?.quality && (
                    <div className="quality-score-panel">
                      <div className="quality-score-heading">
                        <div>
                          <span className="quality-eyebrow">OVERALL QUALITY SCORE</span>
                          <strong className="quality-score-value">{edaReport.quality.score}<small>/100</small></strong>
                        </div>
                        <span className="quality-grade">{edaReport.quality.grade}</span>
                      </div>

                      <div className="quality-track">
                        <span style={{ width: `${edaReport.quality.score}%` }} />
                      </div>

                      <div className="quality-components">
                        <div>
                          <span>Completeness</span>
                          <strong>{edaReport.quality.components.completeness.toFixed(1)}%</strong>
                        </div>
                        <div className="quality-component-track">
                          <span style={{ width: `${edaReport.quality.components.completeness}%` }} />
                        </div>

                        <div>
                          <span>Duplicate-free</span>
                          <strong>{edaReport.quality.components.duplicate_free.toFixed(1)}%</strong>
                        </div>
                        <div className="quality-component-track">
                          <span style={{ width: `${edaReport.quality.components.duplicate_free}%` }} />
                        </div>

                        <div>
                          <span>Column usability</span>
                          <strong>{edaReport.quality.components.column_usability.toFixed(1)}%</strong>
                        </div>
                        <div className="quality-component-track">
                          <span style={{ width: `${edaReport.quality.components.column_usability}%` }} />
                        </div>
                      </div>
                    </div>
                  )}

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

                  {edaReport?.quality && (
                    <>
                      {(edaReport.quality.constant_columns.length > 0 || edaReport.quality.all_missing_columns.length > 0) && (
                        <div className="quality-flags">
                          <h4>Columns to review</h4>
                          {edaReport.quality.constant_columns.length > 0 && (
                            <div>
                              <span>Constant columns</span>
                              <p>{edaReport.quality.constant_columns.join(', ')}</p>
                            </div>
                          )}
                          {edaReport.quality.all_missing_columns.length > 0 && (
                            <div>
                              <span>Entirely empty columns</span>
                              <p>{edaReport.quality.all_missing_columns.join(', ')}</p>
                            </div>
                          )}
                        </div>
                      )}

                      {edaReport.quality.recommendations.length > 0 && (
                        <div className="quality-recommendations">
                          <h4>Recommended actions</h4>
                          <ul>
                            {edaReport.quality.recommendations.map((recommendation, index) => (
                              <li key={`${index}-${recommendation.type}`}>
  <strong>{recommendation.title}</strong>
  <p>{recommendation.description}</p>
</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </>
                  )}
                </div>
              </section>

              <section className="content-card table-card">
                <div className="card-heading table-heading">
                  <div>
                    <h3>Dataset preview</h3>
                    <p>
                      Showing {preview.total_rows === 0 ? 0 : preview.offset + 1}
                      - {preview.offset + preview.preview_count} of {preview.total_rows.toLocaleString()} records
                    </p>
                  </div>
                  <div className="table-actions">
                    <div className="search-box">
                      <Search size={15} />
                      <input
                        value={search}
                        onChange={(event) => setSearch(event.target.value)}
                        placeholder="Search this page..."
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
                          <td className="row-number">{preview.offset + index + 1}</td>
                          {preview.columns.map((column) => (
                            <td key={column}>{row[column] == null ? <span className="null-value">NULL</span> : String(row[column])}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {filteredRows.length === 0 && <div className="no-results">No matching rows found.</div>}
                </div>
                <div className="pagination-controls">
                  <span className="pagination-info">
                    Page {previewPage + 1} of {Math.max(1, Math.ceil(preview.total_rows / PREVIEW_PAGE_SIZE))}
                    {' | '}{filteredRows.length} matching rows on this page
                  </span>
                  <div className="pagination-buttons">
                    <button
                      type="button"
                      className="pagination-button"
                      onClick={() => loadPreviewPage(previewPage - 1)}
                      disabled={previewPage === 0}
                    >
                      Previous
                    </button>
                    <button
                      type="button"
                      className="pagination-button"
                      onClick={() => loadPreviewPage(previewPage + 1)}
                      disabled={(previewPage + 1) * PREVIEW_PAGE_SIZE >= preview.total_rows}
                    >
                      Next
                    </button>
                  </div>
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
                      <span className="column-type">
                        {(() => {
                          const columnInfo = edaReport?.columns?.find(
                            (item) => item.name === column,
                          )
                          const dtype = String(columnInfo?.dtype || '').toLowerCase()

                          if (dtype.startsWith('float')) return 'FLOAT'
                          if (dtype.startsWith('int')) return 'INTEGER'
                          if (dtype.startsWith('bool')) return 'BOOLEAN'
                          if (dtype.includes('datetime')) return 'DATETIME'

                          if (
                            columnInfo &&
                            columnInfo.unique_values >= summary.rows * 0.5
                          ) {
                            return 'STRING'
                          }

                          return 'CATEGORICAL'
                        })()}
                      </span>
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