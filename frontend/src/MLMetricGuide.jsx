function MLMetricGuide({ modelResult }) {
  const confusionMatrix = modelResult.evaluation?.confusion_matrix;
  const perClassMetrics = modelResult.evaluation?.per_class_metrics;
  return (
    <>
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


    {modelResult.task === 'classification' &&

        Array.isArray(perClassMetrics) &&
        perClassMetrics.length > 0 && (
          <section
            className="ml-metric-guide ml-per-class-metrics"
            aria-label="Per-class classification metrics"
          >
            <div className="ml-metric-guide-heading">
              <h5>Per-class performance</h5>
              <p>
                Precision, recall and F1-score are calculated separately
                for each class using the held-out test data.
              </p>
            </div>

            <div className="ml-per-class-metrics-scroll">
              <table className="ml-per-class-metrics-table">
                <thead>
                  <tr>
                    <th scope="col">Class</th>
                    <th scope="col">Precision</th>
                    <th scope="col">Recall</th>
                    <th scope="col">F1-score</th>
                    <th scope="col">Support</th>
                  </tr>
                </thead>
                <tbody>
                  {perClassMetrics.map((item) => (
                    <tr key={item.label}>
                      <th scope="row">{item.label}</th>
                      <td>{(item.precision * 100).toFixed(1)}%</td>
                      <td>{(item.recall * 100).toFixed(1)}%</td>
                      <td>{(item.f1_score * 100).toFixed(1)}%</td>
                      <td>{item.support}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}


    {modelResult.task === 'classification' &&
      Array.isArray(confusionMatrix?.labels) &&
      Array.isArray(confusionMatrix?.matrix) &&
      confusionMatrix.labels.length > 0 && (
        <section className="ml-metric-guide ml-confusion-matrix" aria-label="Confusion matrix">
          <div className="ml-metric-guide-heading">
            <h5>Confusion matrix</h5>
            <p>
              Compare actual classes with the model's predictions.
              Rows represent actual classes; columns represent predicted classes.
              Values on the diagonal are correct predictions. Other cells are
              misclassifications.
            </p>
          </div>

          <div className="ml-confusion-matrix-scroll">
            <table className="ml-confusion-matrix-table">
              <thead>
                <tr>
                  <th className="ml-confusion-corner" scope="col">
                    Actual ↓ / Predicted →
                  </th>
                  {confusionMatrix.labels.map((label) => (
                    <th scope="col" key={`predicted-${label}`}>
                      {label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {confusionMatrix.labels.map((label, rowIndex) => (
                  <tr key={`actual-${label}`}>
                    <th scope="row">{label}</th>
                    {confusionMatrix.labels.map((predictedLabel, columnIndex) => {
                      const count = confusionMatrix.matrix[rowIndex]?.[columnIndex] ?? 0;
                      const isCorrect = rowIndex === columnIndex;

                      return (
                        <td
                          key={`${label}-${predictedLabel}`}
                          className={isCorrect ? 'ml-confusion-correct' : 'ml-confusion-error'}
                        >
                          {count}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="ml-confusion-matrix-legend">
            <span><i className="ml-confusion-legend-correct" /> Correct predictions</span>
            <span><i className="ml-confusion-legend-error" /> Incorrect predictions</span>
          </div>
        </section>
      )}
    </>
  )
}

export default MLMetricGuide