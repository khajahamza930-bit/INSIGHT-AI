import {
  AlertCircle,
  BarChart3,
  CheckCircle2,
  Database,
  Download,
  LoaderCircle,
  Sparkles,
} from 'lucide-react'

function DataCleaningStudio({
  API_BASE,
  dataset,
  summary,
  cleaningSuggestions,
  cleaningSuggestionsLoading,
  cleaningLoading,
  cleaningMissing,
  cleaningTypes,
  cleaningOutliers,
  cleaningDropColumns,
  cleaningDropDuplicates,
  cleaningError,
  cleaningPreview,
  cleaningResult,
  applyCleaningSuggestions,
  updateCleaningMissing,
  updateCleaningType,
  updateCleaningOutlier,
  updateCleaningDropColumn,
  setCleaningDropDuplicates,
  setCleaningPreview,
  setCleaningError,
  handleCleaningPreview,
  handleApplyCleaning,
}) {
  return (<section className="content-card cleaning-studio-card">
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
  )
}

export default DataCleaningStudio