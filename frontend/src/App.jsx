import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  BrainCircuit,
  Play,
  AlertCircle,
  ArrowUpRight,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  CircleHelp,
  Database,
  Download,
  FileJson,
  FileSpreadsheet,
  LayoutDashboard,
  LoaderCircle,
  LogOut,
  Menu,
  RefreshCw,
  Search,
  Settings,
  Sparkles,
  Upload,
  X,
} from 'lucide-react'

import MLMetricGuide from './MLMetricGuide.jsx'

import MLPredictionPanel from './MLPredictionPanel.jsx'
import MLTrainingRecommendation from './MLTrainingRecommendation.jsx'
import DataCleaningStudio from './DataCleaningStudio.jsx'

import AuthScreen from './AuthScreen.jsx'
import './App.css'


const API_BASE = import.meta.env.VITE_API_URL || ''

async function apiFetch(url, options = {}) {
  const method = (options.method || 'GET').toUpperCase()
  const headers = new Headers(options.headers || {})

  if (!['GET', 'HEAD', 'OPTIONS'].includes(method)) {
    const csrfEntry = document.cookie
      .split(';')
      .map((item) => item.trim())
      .find((item) => item.startsWith('insight_csrf='))

    const csrfToken = csrfEntry
      ? decodeURIComponent(csrfEntry.slice('insight_csrf='.length))
      : ''

    if (!csrfToken) {
      throw new Error('The security token is missing. Refresh the page and try again.')
    }

    headers.set('X-CSRF-Token', csrfToken)
  }

  return fetch(url, {
    ...options,
    credentials: 'include',
    headers,
  })
}

const DistributionChart = lazy(() => import('./DistributionChart.jsx'))
const ModelComparisonCharts = lazy(() => import('./ModelComparisonCharts.jsx'))
const FeatureImportanceChart = lazy(() => import('./FeatureImportanceChart.jsx'))

function App() {
  const PREVIEW_PAGE_SIZE = 20
  const [authStatus, setAuthStatus] = useState('checking')
  const [user, setUser] = useState(null)
  const [authNotice, setAuthNotice] = useState('')
  const [authBusy, setAuthBusy] = useState(false)
  const fileInputRef = useRef(null)
  const modelPackageInputRef = useRef(null)
  const datasetLoadRequestRef = useRef(0)
  const distributionRequestRef = useRef(0)
  const datasetLibraryRequestRef = useRef(0)
  const savedModelRequestRef = useRef(0)
  const [savedModels, setSavedModels] = useState([])
  const [savedModelsLoading, setSavedModelsLoading] = useState(false)
  const [savedModelsError, setSavedModelsError] = useState('')
  const [modelDownloadBusy, setModelDownloadBusy] = useState('')
  const [modelImportBusy, setModelImportBusy] = useState(false)
  const [modelImportNotice, setModelImportNotice] = useState('')
  const [selectedModelIds, setSelectedModelIds] = useState([])
  const [modelComparison, setModelComparison] = useState(null)
  const [comparisonLoading, setComparisonLoading] = useState(false)
  const [comparisonError, setComparisonError] = useState('')
  const [experimentSearch, setExperimentSearch] = useState('')
  const [experimentTaskFilter, setExperimentTaskFilter] = useState('all')
  const [experimentAlgorithmFilter, setExperimentAlgorithmFilter] = useState('all')
  const [experimentSort, setExperimentSort] = useState('newest')

  const selectedModels = savedModels.filter((model) =>
    selectedModelIds.includes(model.model_id),
  )
  const comparisonCompatible =
    selectedModels.length >= 2 &&
    selectedModels.length <= 4 &&
    selectedModels.every(
      (model) =>
        model.dataset_id === selectedModels[0].dataset_id &&
        model.target_column === selectedModels[0].target_column &&
        model.task === selectedModels[0].task,
    )
  const bestModelIds = useMemo(() => {
    const groups = new Map()

    savedModels.forEach((model) => {
      const metricName =
        model.task === 'classification'
          ? 'accuracy'
          : model.task === 'regression'
            ? 'r2'
            : null
      const score = metricName ? model.metrics?.[metricName] : null

      if (!Number.isFinite(score)) return

      const groupKey = [
        model.dataset_id,
        model.target_column,
        model.task,
      ].join('::')

      const current = groups.get(groupKey)
      if (!current || score > current.score) {
        groups.set(groupKey, { model_id: model.model_id, score })
      }
    })

    return new Set(
      [...groups.values()].map((entry) => entry.model_id),
    )
  }, [savedModels])

  const experimentAlgorithms = useMemo(
    () => [...new Set(savedModels.map((model) => model.algorithm).filter(Boolean))].sort(),
    [savedModels],
  )

  const visibleModels = useMemo(() => {
    const query = experimentSearch.trim().toLowerCase()

    const filtered = savedModels.filter((model) => {
      const searchableText = [
        model.algorithm,
        model.dataset_filename,
        model.target_column,
      ].filter(Boolean).join(' ').toLowerCase()

      return (
        (!query || searchableText.includes(query)) &&
        (experimentTaskFilter === 'all' || model.task === experimentTaskFilter) &&
        (experimentAlgorithmFilter === 'all' ||
          model.algorithm === experimentAlgorithmFilter)
      )
    })

    return [...filtered].sort((a, b) => {
      if (experimentSort === 'oldest') {
        return Date.parse(a.created_at || 0) - Date.parse(b.created_at || 0)
      }
      if (experimentSort === 'best') {
        const aIsBest = bestModelIds.has(a.model_id)
        const bIsBest = bestModelIds.has(b.model_id)

        if (aIsBest !== bIsBest) return aIsBest ? -1 : 1
      }
      return Date.parse(b.created_at || 0) - Date.parse(a.created_at || 0)
    })
  }, [
    savedModels,
    experimentSearch,
    experimentTaskFilter,
    experimentAlgorithmFilter,
    experimentSort,
    bestModelIds,
  ])

  const accountSessionRef = useRef(user?.id || null)
  const [datasetLibrary, setDatasetLibrary] = useState([])
  const [datasetLibraryLoading, setDatasetLibraryLoading] = useState(false)
  const [datasetLibraryError, setDatasetLibraryError] = useState('')
  const [datasetOpeningId, setDatasetOpeningId] = useState(null)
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
  const [trainingAlgorithm, setTrainingAlgorithm] = useState('random_forest')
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

  useEffect(() => {
    let active = true

    async function checkSession() {
      try {
        const response = await apiFetch(API_BASE + '/auth/me', {
          credentials: 'include',
          headers: { Accept: 'application/json' },
        })
        const result = await response.json().catch(() => ({}))

        if (!active) return

        if (response.ok && result.user) {
          accountSessionRef.current = result.user.id
          setUser(result.user)
        } else if (response.status !== 401) {
          setAuthNotice(result.detail || 'Could not verify your session. Please sign in.')
        }
      } catch {
        if (active) {
          setAuthNotice('Unable to connect to INSIGHT-AI. Please check that the backend is running.')
        }
      } finally {
        if (active) setAuthStatus('ready')
      }
    }

    checkSession()

    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    let active = true
    const requestId = ++datasetLibraryRequestRef.current

    if (!user?.id) {
      return () => {
        active = false
      }
    }

    async function loadLibrary() {
      setDatasetLibraryLoading(true)
      setDatasetLibraryError('')

      try {
        const response = await apiFetch(`${API_BASE}/datasets`)
        const result = await response.json().catch(() => ({}))

        if (!response.ok) {
          throw new Error(result.detail || 'Could not load your saved datasets.')
        }

        if (active && requestId === datasetLibraryRequestRef.current) {
          setDatasetLibrary(Array.isArray(result.datasets) ? result.datasets : [])
        }
      } catch (libraryError) {
        if (active && requestId === datasetLibraryRequestRef.current) {
          setDatasetLibraryError(
            libraryError.message || 'Could not load your saved datasets.',
          )
        }
      } finally {
        if (active && requestId === datasetLibraryRequestRef.current) {
          setDatasetLibraryLoading(false)
        }
      }
    }

    loadLibrary()

    return () => {
      active = false
    }
  }, [user?.id])

  useEffect(() => {
    let active = true
    const requestId = ++savedModelRequestRef.current

    if (!user?.id) {
      return () => {
        active = false
      }
    }

    async function loadSavedModels() {
      setSavedModels([])
      setSavedModelsLoading(true)
      setSavedModelsError('')

      try {
        const response = await apiFetch(`${API_BASE}/models`)
        const result = await response.json().catch(() => ({}))

        if (!response.ok) {
          throw new Error(result.detail || 'Could not load your saved models.')
        }

        if (active && requestId === savedModelRequestRef.current) {
          setSavedModels(Array.isArray(result.models) ? result.models : [])
        }
      } catch (modelError) {
        if (active && requestId === savedModelRequestRef.current) {
          setSavedModelsError(
            modelError.message || 'Could not load your saved models.',
          )
        }
      } finally {
        if (active && requestId === savedModelRequestRef.current) {
          setSavedModelsLoading(false)
        }
      }
    }

    loadSavedModels()

    return () => {
      active = false
    }
  }, [user?.id])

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

  const accountInitial = (user?.email?.[0] || 'U').toUpperCase()

  async function handleLogout() {
    setAuthBusy(true)
    setAuthNotice('')

    try {
      const csrfEntry = document.cookie
        .split(';')
        .map((item) => item.trim())
        .find((item) => item.startsWith('insight_csrf='))

      const csrfToken = csrfEntry
        ? decodeURIComponent(csrfEntry.slice('insight_csrf='.length))
        : ''

      if (!csrfToken) {
        throw new Error('The security token is missing. Refresh the page and try again.')
      }

      const response = await apiFetch(API_BASE + '/auth/logout', {
        method: 'POST',
        credentials: 'include',
        headers: {
          Accept: 'application/json',
          'X-CSRF-Token': csrfToken,
        },
      })

      if (!response.ok) {
        const result = await response.json().catch(() => ({}))
        throw new Error(result.detail || 'Sign out failed. Please try again.')
      }

      // Invalidate pending requests and clear account-owned UI state.
      accountSessionRef.current = null
      datasetLibraryRequestRef.current += 1
      setDatasetLibrary([])
      setDatasetLibraryLoading(false)
      setDatasetLibraryError('')
      setDatasetOpeningId(null)
      resetDataset()
      setLoading(false)

      setUser(null)
      setAuthNotice('')
      setError('')
      setAuthStatus('ready')
    } catch (logoutError) {
      setAuthNotice(logoutError.message || 'Unable to sign out. Please try again.')
    } finally {
      setAuthBusy(false)
    }
  }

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
      const response = await apiFetch(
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
      apiFetch(`${API_BASE}/datasets/${datasetInfo.dataset_id}/summary`),
      apiFetch(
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
      const suggestionsResponse = await apiFetch(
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
      const edaResponse = await apiFetch(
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
      const response = await apiFetch(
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

  async function refreshDatasetLibrary() {
    if (!user?.id) return

    const requestId = ++datasetLibraryRequestRef.current
    setDatasetLibraryLoading(true)
    setDatasetLibraryError('')

    try {
      const response = await apiFetch(`${API_BASE}/datasets`)
      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Could not refresh your saved datasets.')
      }

      if (requestId === datasetLibraryRequestRef.current) {
        setDatasetLibrary(Array.isArray(result.datasets) ? result.datasets : [])
      }
    } catch (libraryError) {
      if (requestId === datasetLibraryRequestRef.current) {
        setDatasetLibraryError(
          libraryError.message || 'Could not refresh your saved datasets.',
        )
      }
    } finally {
      if (requestId === datasetLibraryRequestRef.current) {
        setDatasetLibraryLoading(false)
      }
    }
  }

  async function refreshSavedModels() {
    if (!user?.id) return

    const requestId = ++savedModelRequestRef.current
    setSavedModelsLoading(true)
    setSavedModelsError('')

    try {
      const response = await apiFetch(`${API_BASE}/models`)
      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Could not refresh your saved models.')
      }

      if (requestId === savedModelRequestRef.current) {
        setSavedModels(Array.isArray(result.models) ? result.models : [])
      }
    } catch (modelError) {
      if (requestId === savedModelRequestRef.current) {
        setSavedModelsError(
          modelError.message || 'Could not refresh your saved models.',
        )
      }
    } finally {
      if (requestId === savedModelRequestRef.current) {
        setSavedModelsLoading(false)
      }
    }
  }

  function toggleModelSelection(model) {
    const modelId = model.model_id
    const alreadySelected = selectedModelIds.includes(modelId)

    if (alreadySelected) {
      setSelectedModelIds((current) =>
        current.filter((id) => id !== modelId),
      )
      setModelComparison(null)
      setComparisonError('')
      return
    }

    if (selectedModelIds.length >= 4) return

    const firstSelected = selectedModels[0]
    if (
      firstSelected &&
      (
        model.dataset_id !== firstSelected.dataset_id ||
        model.target_column !== firstSelected.target_column ||
        model.task !== firstSelected.task
      )
    ) {
      return
    }

    setSelectedModelIds((current) => [...current, modelId])
    setModelComparison(null)
    setComparisonError('')
  }

  async function handleModelDownload(modelId, format) {
    if (!modelId || modelDownloadBusy) return

    const actionKey = `${modelId}:${format}`
    setModelDownloadBusy(actionKey)
    setSavedModelsError('')

    try {
      const endpoint = format === 'joblib'
        ? 'download'
        : format === 'package'
          ? 'package'
          : 'export'
      const response = await apiFetch(
        `${API_BASE}/models/${encodeURIComponent(modelId)}/${endpoint}`,
      )

      if (!response.ok) {
        const result = await response.json().catch(() => ({}))
        throw new Error(
          result.detail || `Could not download ${format.toUpperCase()} file.`,
        )
      }

      const blob = await response.blob()
      const objectUrl = URL.createObjectURL(blob)
      const link = document.createElement('a')

      link.href = objectUrl
      link.download = format === 'joblib'
        ? `insight-ai-model-${modelId}.joblib`
        : format === 'package'
          ? `insight-ai-model-${modelId}.insightmodel`
          : `insight-ai-model-${modelId}.json`

      document.body.appendChild(link)
      link.click()
      link.remove()

      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000)
    } catch (downloadError) {
      setSavedModelsError(
        downloadError.message || 'The model download failed.',
      )
    } finally {
      setModelDownloadBusy('')
    }
  }

  async function handleModelPackageImport(event) {
    const file = event.target.files?.[0]
    if (!file) return

    setModelImportNotice('')
    setSavedModelsError('')

    if (!file.name.toLowerCase().endsWith('.insightmodel')) {
      setSavedModelsError('Only .insightmodel files are accepted.')
      event.target.value = ''
      return
    }

    const formData = new FormData()
    formData.append('file', file)
    setModelImportBusy(true)

    try {
      const response = await apiFetch(`${API_BASE}/models/import`, {
        method: 'POST',
        body: formData,
      })
      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Could not restore this model package.')
      }

      await refreshSavedModels()
      setSelectedModelIds([])
      setModelImportNotice(
        `Model restored successfully. New model ID: ${result.model_id || 'available in your library'}.`,
      )
    } catch (importError) {
      setSavedModelsError(importError.message || 'Model import failed.')
    } finally {
      setModelImportBusy(false)
      event.target.value = ''
    }
  }

  async function handleCompareModels() {
    if (!comparisonCompatible || comparisonLoading) return

    setComparisonLoading(true)
    setComparisonError('')
    setModelComparison(null)

    try {
      const response = await apiFetch(`${API_BASE}/models/compare`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_ids: selectedModelIds }),
      })
      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Could not compare the selected models.')
      }

      setModelComparison(result)
    } catch (error) {
      setComparisonError(
        error.message || 'Could not compare the selected models.',
      )
    } finally {
      setComparisonLoading(false)
    }
  }

  function clearModelSelection() {
    setSelectedModelIds([])
    setModelComparison(null)
    setComparisonError('')
  }

  async function handleUpload(selectedFile) {
    if (!selectedFile || !user?.id) return

    const uploadAccountId = user.id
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

      const response = await apiFetch(`${API_BASE}/datasets/upload`, {
        method: 'POST',
        body: formData,
      })

      const result = await response.json()

      if (!response.ok) {
        throw new Error(result.detail || 'Dataset upload failed.')
      }

      if (accountSessionRef.current !== uploadAccountId) return

      await refreshDatasetLibrary()

      if (accountSessionRef.current !== uploadAccountId) return

      await loadDataset(result)

      if (accountSessionRef.current !== uploadAccountId) return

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
      const response = await apiFetch(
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
      const response = await apiFetch(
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
      const response = await apiFetch(
        `${API_BASE}/datasets/${dataset.dataset_id}/train`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            target_column: targetColumn,
            task: trainingTask,
            algorithm: trainingAlgorithm,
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

      const response = await apiFetch(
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
    setPredictionValues({})
    setTrainingTask('auto')
    setTrainingError('')
    setCleaningMissing({})
    setCleaningTypes({})
    setCleaningOutliers({})
    setCleaningDropColumns([])
    setCleaningSuggestions(null)
    setCleaningSuggestionsLoading(false)
    setCleaningDropDuplicates(false)
    setCleaningPreview(null)
    setCleaningResult(null)
    setCleaningLoading(false)
    setCleaningError('')
    setPreviewPage(0)
    setSearch('')
    setError('')
  }

  const navigation = [
    { label: 'Overview', icon: LayoutDashboard },
    { label: 'Datasets', icon: Database },
    { label: 'Saved Models', icon: BrainCircuit },
    { label: 'Analytics', icon: BarChart3 },
  ]

  if (authStatus === 'checking') {
    return (
      <main className="auth-screen" role="status" aria-live="polite">
        <LoaderCircle size={26} className="auth-loading-icon" />
        <span>Checking your session...</span>
      </main>
    )
  }

  if (!user) {
    return (
      <AuthScreen
        onAuthenticated={(authenticatedUser) => {
          accountSessionRef.current = authenticatedUser.id
          setUser(authenticatedUser)
          setAuthNotice('')
          setAuthStatus('ready')
        }}
        notice={authNotice}
      />
    )
  }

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
          <div className="workspace-avatar">{accountInitial}</div>
          <div className="workspace-info">
            <strong>My workspace</strong>
            <span>{user.email}</span>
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
              {label === 'Datasets' && datasetLibrary.length > 0 && (
                <span className="nav-count">{datasetLibrary.length}</span>
              )}
              {label === 'Saved Models' && savedModels.length > 0 && (
                <span className="nav-count">{savedModels.length}</span>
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
            <div className="profile-avatar">{accountInitial}</div>
            <div className="profile-info">
              <strong>{user.email}</strong>
              <span>Signed in</span>
            </div>
            <button
              className="signout-button"
              onClick={handleLogout}
              disabled={authBusy}
              aria-label="Sign out"
              title="Sign out"
            >
              {authBusy ? <LoaderCircle size={16} /> : <LogOut size={16} />}
              <span>{authBusy ? 'Signing out...' : 'Sign out'}</span>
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
            <div className="topbar-avatar">{accountInitial}</div>
          </div>
        </header>

        <div className="page-content">
          <section className="page-heading">
            <div>
              <div className="eyebrow"><span /> YOUR DATA, MADE CLEAR</div>
              <h1>
                {activeNav === 'Datasets'
                  ? 'Your datasets'
                  : activeNav === 'Saved Models'
                    ? 'Saved models'
                    : activeNav === 'Analytics'
                      ? 'Analytics'
                      : 'Good to see you.'}
              </h1>
              <p>
                {activeNav === 'Datasets'
                  ? 'Manage and explore your uploaded data.'
                  : activeNav === 'Saved Models'
                    ? 'Review your trained models and their performance.'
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

          {activeNav === 'Datasets' ? (
            <section className="dataset-library">
              <div className="dataset-library-heading">
                <div>
                  <h2>Saved datasets</h2>
                  <p>Your uploaded files are saved to your account and can be reopened anytime.</p>
                </div>
                <button
                  className="secondary-button"
                  type="button"
                  onClick={refreshDatasetLibrary}
                  disabled={datasetLibraryLoading}
                >
                  {datasetLibraryLoading
                    ? <LoaderCircle className="spin" size={16} />
                    : <RefreshCw size={16} />}
                  Refresh
                </button>
              </div>

              {datasetLibraryError && (
                <div className="dataset-library-error" role="alert">
                  <AlertCircle size={17} />
                  <span>{datasetLibraryError}</span>
                  <button type="button" onClick={refreshDatasetLibrary}>
                    Try again
                  </button>
                </div>
              )}

              {datasetLibraryLoading && datasetLibrary.length === 0 ? (
                <div className="dataset-library-empty" role="status">
                  <LoaderCircle className="spin" size={25} />
                  <strong>Loading your datasets...</strong>
                  <span>Fetching files saved to your account.</span>
                </div>
              ) : datasetLibrary.length > 0 ? (
                <div className="dataset-library-grid">
                  {datasetLibrary.map((item) => (
                    <article className="dataset-library-card" key={item.dataset_id}>
                      <div className="dataset-library-card-header">
                        <div className="dataset-file-icon">
                          <FileSpreadsheet size={21} />
                        </div>
                        <span className="dataset-library-type">
                          {String(item.file_type || 'FILE').toUpperCase()}
                        </span>
                      </div>

                      <h3 title={item.filename}>{item.filename}</h3>

                      <div className="dataset-library-meta">
                        <span><strong>{Number(item.rows || 0).toLocaleString()}</strong> rows</span>
                        <span><strong>{Number(item.columns || 0).toLocaleString()}</strong> columns</span>
                        <span>
                          <strong>
                            {Number(item.size_bytes || 0) < 1024
                              ? `${Number(item.size_bytes || 0)} B`
                              : Number(item.size_bytes || 0) < 1048576
                                ? `${(Number(item.size_bytes || 0) / 1024).toFixed(1)} KB`
                                : `${(Number(item.size_bytes || 0) / 1048576).toFixed(1)} MB`}
                          </strong>
                          {' '}size
                        </span>
                      </div>

                      <div className="dataset-library-card-footer">
                        <span>
                          {item.created_at
                            ? new Date(item.created_at).toLocaleDateString()
                            : 'Saved dataset'}
                        </span>
                        <button
                          className="primary-button"
                          type="button"
                          disabled={datasetOpeningId !== null || loading}
                          onClick={async () => {
                            setDatasetOpeningId(item.dataset_id)
                            setError('')
                            try {
                              await loadDataset(item)
                              setActiveNav('Overview')
                            } catch (openError) {
                              setError(
                                openError.message || 'Could not open this saved dataset.',
                              )
                            } finally {
                              setDatasetOpeningId(null)
                            }
                          }}
                        >
                          {datasetOpeningId === item.dataset_id
                            ? <LoaderCircle className="spin" size={15} />
                            : <ArrowUpRight size={15} />}
                          {datasetOpeningId === item.dataset_id ? 'Opening...' : 'Open dataset'}
                        </button>
                      </div>
                    </article>
                  ))}
                </div>
              ) : (
                <div className="dataset-library-empty">
                  <div className="dataset-library-empty-icon">
                    <Database size={25} />
                  </div>
                  <strong>No saved datasets yet</strong>
                  <span>Upload a CSV or Excel file to add it to your library.</span>
                  <button
                    className="primary-button"
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={loading}
                  >
                    <Upload size={16} />
                    Upload dataset
                  </button>
                </div>
              )}
            </section>
          ) : activeNav === 'Saved Models' ? (
            <section className="saved-models-library">
              <div className="dataset-library-heading">
                <div>
                  <h2>Your model library</h2>
                  <p>Models trained in your workspace, with their saved evaluation metrics.</p>
                </div>
                <div className="model-library-heading-actions">
                  <input
                    ref={modelPackageInputRef}
                    className="visually-hidden"
                    type="file"
                    accept=".insightmodel,application/octet-stream"
                    onChange={handleModelPackageImport}
                    tabIndex={-1}
                  />
                  <button
                    className="secondary-button"
                    type="button"
                    onClick={() => modelPackageInputRef.current?.click()}
                    disabled={modelImportBusy}
                  >
                    {modelImportBusy
                      ? <LoaderCircle className="spin" size={16} />
                      : <Upload size={16} />}
                    {modelImportBusy ? 'Restoring...' : 'Import Model'}
                  </button>
                  <button
                    className="secondary-button"
                    type="button"
                    onClick={refreshSavedModels}
                    disabled={savedModelsLoading}
                  >
                    {savedModelsLoading
                      ? <LoaderCircle className="spin" size={16} />
                      : <RefreshCw size={16} />}
                    Refresh
                  </button>
                </div>
              </div>

              {modelImportNotice && (
                <p className="model-import-notice" role="status">
                  <CheckCircle2 size={15} />
                  {modelImportNotice}
                </p>
              )}

              <section className="experiment-summary" aria-label="Experiment summary">
                <article>
                  <span>Total training runs</span>
                  <strong>{savedModels.length}</strong>
                </article>
                <article>
                  <span>Classification runs</span>
                  <strong>{savedModels.filter((model) => model.task === 'classification').length}</strong>
                </article>
                <article>
                  <span>Regression runs</span>
                  <strong>{savedModels.filter((model) => model.task === 'regression').length}</strong>
                </article>
              </section>

              <section className="experiment-controls" aria-label="Experiment history filters">
                <label className="experiment-search">
                  <span>Search experiments</span>
                  <input
                    type="search"
                    value={experimentSearch}
                    onChange={(event) => setExperimentSearch(event.target.value)}
                    placeholder="Search algorithm, dataset, or target..."
                  />
                </label>
                <label>
                  <span>Task</span>
                  <select
                    value={experimentTaskFilter}
                    onChange={(event) => setExperimentTaskFilter(event.target.value)}
                  >
                    <option value="all">All tasks</option>
                    <option value="classification">Classification</option>
                    <option value="regression">Regression</option>
                  </select>
                </label>
                <label>
                  <span>Algorithm</span>
                  <select
                    value={experimentAlgorithmFilter}
                    onChange={(event) => setExperimentAlgorithmFilter(event.target.value)}
                  >
                    <option value="all">All algorithms</option>
                    {experimentAlgorithms.map((algorithm) => (
                      <option value={algorithm} key={algorithm}>{algorithm.replaceAll('_', ' ')}</option>
                    ))}
                  </select>
                </label>
                <label>
                  <span>Sort by</span>
                  <select
                    value={experimentSort}
                    onChange={(event) => setExperimentSort(event.target.value)}
                  >
                    <option value="newest">Newest first</option>
                    <option value="oldest">Oldest first</option>
                    <option value="best">Best runs first</option>
                  </select>
                </label>
              </section>

              <p className="experiment-results-count">
                Showing {visibleModels.length} of {savedModels.length} training runs
              </p>

              <section className="model-comparison-toolbar" aria-label="Model comparison selection">
                <div>
                  <strong>Compare saved models</strong>
                  <span>
                    {selectedModelIds.length} of 4 selected
                    {selectedModels.length > 0
                      ? ` | ${selectedModels[0].task} | ${selectedModels[0].target_column}`
                      : ' Select models trained on the same dataset and target'}
                  </span>
                </div>
                <div className="model-comparison-actions">
                  <button
                    className="secondary-button"
                    type="button"
                    onClick={clearModelSelection}
                    disabled={selectedModelIds.length === 0 || comparisonLoading}
                  >
                    Clear
                  </button>
                  <button
                    className="primary-button"
                    type="button"
                    onClick={handleCompareModels}
                    disabled={!comparisonCompatible || comparisonLoading}
                  >
                    {comparisonLoading
                      ? <LoaderCircle className="spin" size={16} />
                      : <BarChart3 size={16} />}
                    {comparisonLoading ? 'Comparing...' : 'Compare models'}
                  </button>
                </div>
              </section>

              {comparisonError && (
                <div className="dataset-library-error" role="alert">
                  <AlertCircle size={17} />
                  <span>{comparisonError}</span>
                </div>
              )}

              {modelComparison && (
                <section className="model-comparison-panel" aria-label="Model comparison results">
                  <div className="model-comparison-heading">
                    <div>
                      <span className="model-comparison-eyebrow">COMPARISON RESULTS</span>
                      <h3>{modelComparison.dataset_filename || 'Selected dataset'}</h3>
                      <p>
                        Target: {modelComparison.target_column} | {modelComparison.task}
                      </p>
                    </div>
                    <button
                      className="secondary-button"
                      type="button"
                      onClick={() => setModelComparison(null)}
                    >
                      Close results
                    </button>
                  </div>

                  <Suspense fallback={<div className="empty-chart">Loading comparison charts...</div>}>
                    <ModelComparisonCharts modelComparison={modelComparison} />
                  </Suspense>

                  <div className="model-comparison-table-wrap">
                    <table className="model-comparison-table">
                      <thead>
                        <tr>
                          <th>Algorithm</th>
                          {(modelComparison.task === 'classification'
                            ? ['accuracy', 'f1_weighted']
                            : ['mae', 'rmse', 'r2']
                          ).map((metric) => (
                            <th key={metric}>{metric.replaceAll('_', ' ')}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {modelComparison.models.map((model) => (
                          <tr key={model.model_id}>
                            <td>{model.algorithm || 'Saved model'}</td>
                            {(modelComparison.task === 'classification'
                              ? ['accuracy', 'f1_weighted']
                              : ['mae', 'rmse', 'r2']
                            ).map((metric) => (
                              <td key={metric}>
                                {['accuracy', 'f1_weighted'].includes(metric)
                                  ? `${(model.metrics[metric] * 100).toFixed(2)}%`
                                  : model.metrics[metric].toFixed(4)}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {savedModelsError && (
                <div className="dataset-library-error" role="alert">
                  <AlertCircle size={17} />
                  <span>{savedModelsError}</span>
                  <button type="button" onClick={refreshSavedModels}>
                    Try again
                  </button>
                </div>
              )}

              {savedModelsLoading && savedModels.length === 0 ? (
                <div className="dataset-library-empty" role="status">
                  <LoaderCircle className="spin" size={25} />
                  <strong>Loading your saved models...</strong>
                  <span>Fetching models saved to your account.</span>
                </div>
              ) : visibleModels.length > 0 ? (
                <div className="saved-models-grid">
                  {visibleModels.map((model) => {
                    const metrics =
                      model.metrics && typeof model.metrics === 'object'
                        ? Object.entries(model.metrics).filter(
                            ([, value]) =>
                              typeof value === 'number' && Number.isFinite(value),
                          )
                        : []

                    return (
                      <article className="saved-model-card" key={model.model_id}>
                        <div className="saved-model-card-top">
                          <div className="saved-model-icon">
                            <BrainCircuit size={21} />
                          </div>
                          <span className="dataset-library-type">
                            {model.task === 'classification'
                              ? 'CLASSIFICATION'
                              : model.task === 'regression'
                                ? 'REGRESSION'
                                : String(model.task || 'MODEL').toUpperCase()}
                          </span>
                          {bestModelIds.has(model.model_id) && (
                            <span className="experiment-best-badge">
                              BEST RUN
                            </span>
                          )}
                        </div>

                        <button
                          className={`model-selection-button ${
                            selectedModelIds.includes(model.model_id) ? 'selected' : ''
                          }`}
                          type="button"
                          aria-pressed={selectedModelIds.includes(model.model_id)}
                          disabled={
                            !selectedModelIds.includes(model.model_id) &&
                            (
                              selectedModelIds.length >= 4 ||
                              (
                                selectedModels.length > 0 &&
                                (
                                  model.dataset_id !== selectedModels[0].dataset_id ||
                                  model.target_column !== selectedModels[0].target_column ||
                                  model.task !== selectedModels[0].task
                                )
                              )
                            )
                          }
                          onClick={() => toggleModelSelection(model)}
                        >
                          {selectedModelIds.includes(model.model_id) ? 'Selected' : 'Select to compare'}
                        </button>

                        <h3 title={model.algorithm || 'Saved model'}>
                          {model.algorithm || 'Saved model'}
                        </h3>

                        <div className="saved-model-details">
                          <div>
                            <span>Dataset</span>
                            <strong title={model.dataset_filename || model.dataset_id}>
                              {model.dataset_filename || 'Dataset unavailable'}
                            </strong>
                          </div>
                          <div>
                            <span>Target column</span>
                            <strong title={model.target_column || 'Not available'}>
                              {model.target_column || 'Not available'}
                            </strong>
                          </div>
                        </div>

                        <div className="saved-model-metrics">
                          <div className="saved-model-metrics-heading">
                            <strong>Evaluation metrics</strong>
                            <span>{metrics.length} available</span>
                          </div>

                          {metrics.length > 0 ? (
                            <div className="saved-model-metrics-grid">
                              {metrics.map(([name, value]) => {
                                const isRate = [
                                  'accuracy',
                                  'f1_weighted',
                                  'precision',
                                  'recall',
                                ].includes(name.toLowerCase())

                                return (
                                  <div className="saved-model-metric" key={name}>
                                    <span>{name.replaceAll('_', ' ')}</span>
                                    <strong>
                                      {isRate
                                        ? `${(value * 100).toFixed(1)}%`
                                        : value.toFixed(3)}
                                    </strong>
                                  </div>
                                )
                              })}
                            </div>
                          ) : (
                            <p className="saved-model-no-metrics">
                              No numeric evaluation metrics are available.
                            </p>
                          )}
                        </div>

                        <div className="saved-model-footer">
                          <span title={model.model_id}>
                            ID {String(model.model_id || '').slice(0, 8)}
                          </span>
                          <span>
                            {model.created_at &&
                            !Number.isNaN(Date.parse(model.created_at))
                              ? new Date(model.created_at).toLocaleDateString()
                              : 'Saved model'}
                          </span>
                        </div>

                        <div className="saved-model-download-actions">
                          <button
                            className="model-download-button"
                            type="button"
                            onClick={() => handleModelDownload(model.model_id, 'joblib')}
                            disabled={Boolean(modelDownloadBusy)}
                          >
                            {modelDownloadBusy === `${model.model_id}:joblib` ? (
                              <LoaderCircle className="spin" size={14} />
                            ) : (
                              <Download size={14} />
                            )}
                            Download model
                          </button>
                          <button
                            className="model-download-button"
                            type="button"
                            onClick={() => handleModelDownload(model.model_id, 'json')}
                            disabled={Boolean(modelDownloadBusy)}
                          >
                            {modelDownloadBusy === `${model.model_id}:json` ? (
                              <LoaderCircle className="spin" size={14} />
                            ) : (
                              <FileJson size={14} />
                            )}
                            Export JSON
                          </button>
                          <button
                            className="model-download-button"
                            type="button"
                            onClick={() => handleModelDownload(model.model_id, 'package')}
                            disabled={Boolean(modelDownloadBusy)}
                          >
                            {modelDownloadBusy === `${model.model_id}:package` ? (
                              <LoaderCircle className="spin" size={14} />
                            ) : (
                              <Download size={14} />
                            )}
                            Export Package
                          </button>
                        </div>
                      </article>
                    )
                  })}
                </div>
              ) : (
                <div className="dataset-library-empty">
                  <div className="dataset-library-empty-icon">
                    <BrainCircuit size={25} />
                  </div>
                  <strong>
                    {savedModels.length === 0
                      ? 'No saved models yet'
                      : 'No experiments match these filters'}
                  </strong>
                  <span>
                    {savedModels.length === 0
                      ? 'Train a model from one of your datasets and it will appear here.'
                      : 'Try changing your search or filter settings to see more training runs.'}
                  </span>
                  <button
                    className="primary-button"
                    type="button"
                    onClick={() => setActiveNav('Datasets')}
                  >
                    <Database size={16} />
                    Explore datasets
                  </button>
                </div>
              )}
            </section>
          ) : !dataset ? (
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

              <DataCleaningStudio
                API_BASE={API_BASE}
                dataset={dataset}
                summary={summary}
                cleaningSuggestions={cleaningSuggestions}
                cleaningSuggestionsLoading={cleaningSuggestionsLoading}
                cleaningLoading={cleaningLoading}
                cleaningMissing={cleaningMissing}
                cleaningTypes={cleaningTypes}
                cleaningOutliers={cleaningOutliers}
                cleaningDropColumns={cleaningDropColumns}
                cleaningDropDuplicates={cleaningDropDuplicates}
                cleaningError={cleaningError}
                cleaningPreview={cleaningPreview}
                cleaningResult={cleaningResult}
                applyCleaningSuggestions={applyCleaningSuggestions}
                updateCleaningMissing={updateCleaningMissing}
                updateCleaningType={updateCleaningType}
                updateCleaningOutlier={updateCleaningOutlier}
                updateCleaningDropColumn={updateCleaningDropColumn}
                setCleaningDropDuplicates={setCleaningDropDuplicates}
                setCleaningPreview={setCleaningPreview}
                setCleaningError={setCleaningError}
                handleCleaningPreview={handleCleaningPreview}
                handleApplyCleaning={handleApplyCleaning}
              />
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
                        setTrainingAlgorithm('random_forest')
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

                  <label className="ml-field">
                    <span>Training algorithm</span>
                    <small className="ml-field-help">
                      Choose the learning algorithm for this training run.
                    </small>
                    <select
                      value={trainingAlgorithm}
                      onChange={(event) => {
                        setTrainingAlgorithm(event.target.value)
                        setModelResult(null)
                        setPredictionResult(null)
                      }}
                      disabled={training}
                    >
                      <option value="random_forest">Random Forest</option>
                      <option value="decision_tree">Decision Tree</option>
                      {trainingTask !== 'regression' && (
                        <option value="logistic_regression">
                          Logistic Regression
                        </option>
                      )}
                      {trainingTask !== 'classification' && (
                        <option value="linear_regression">
                          Linear Regression
                        </option>
                      )}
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

                <MLTrainingRecommendation edaReport={edaReport} targetColumn={targetColumn} trainingTask={trainingTask} />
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

                    <MLMetricGuide modelResult={modelResult} />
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

                                        {modelResult.feature_importance?.length > 0 && (
                      <Suspense fallback={<div className="empty-chart">Loading feature importance...</div>}>
                        <FeatureImportanceChart
                          featureImportance={modelResult.feature_importance}
                        />
                      </Suspense>
                    )}

                    <MLPredictionPanel
                      modelResult={modelResult}
                      summary={summary}
                      predictionValues={predictionValues}
                      setPredictionValues={setPredictionValues}
                      predicting={predicting}
                      predictionError={predictionError}
                      predictionResult={predictionResult}
                      handlePredict={handlePredict}
                    />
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
                        <Suspense fallback={<div className="empty-chart">Loading chart...</div>}>
                          <DistributionChart data={chartData} />
                        </Suspense>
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