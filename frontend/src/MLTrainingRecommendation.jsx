import { BrainCircuit } from 'lucide-react'

function MLTrainingRecommendation({ edaReport, targetColumn, trainingTask }) {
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
}

export default MLTrainingRecommendation