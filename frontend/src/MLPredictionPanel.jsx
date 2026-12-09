import {
  AlertCircle,
  CheckCircle2,
  LoaderCircle,
  Send,
  Sparkles,
} from 'lucide-react'

function MLPredictionPanel({
  modelResult,
  summary,
  predictionValues,
  setPredictionValues,
  predicting,
  predictionError,
  predictionResult,
  handlePredict,
}) {
  return (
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
  )
}

export default MLPredictionPanel