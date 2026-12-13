import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

function ModelComparisonCharts({ modelComparison }) {
  const metrics = modelComparison.task === 'classification'
    ? [
        { key: 'accuracy', label: 'Accuracy', suffix: '%', multiplier: 100 },
        { key: 'f1_weighted', label: 'Weighted F1', suffix: '%', multiplier: 100 },
      ]
    : [
        { key: 'mae', label: 'Mean Absolute Error', suffix: '', multiplier: 1 },
        { key: 'rmse', label: 'Root Mean Squared Error', suffix: '', multiplier: 1 },
        { key: 'r2', label: 'R-squared Score', suffix: '', multiplier: 1 },
      ]

  return (
    <div className="model-comparison-chart-grid">
      {metrics.map((metric) => {
        const chartData = modelComparison.models.map((model) => ({
          name: model.algorithm || 'Model',
          value: model.metrics[metric.key] * metric.multiplier,
        }))

        return (
          <article className="model-comparison-chart-card" key={metric.key}>
            <div className="model-comparison-chart-title">
              <strong>{metric.label}</strong>
              <span>
                {['mae', 'rmse'].includes(metric.key)
                  ? 'Lower is better'
                  : 'Higher is better'}
              </span>
            </div>
            <div className="model-comparison-chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 8, right: 8, left: -18, bottom: 8 }}>
                  <CartesianGrid stroke="#26394b" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="name"
                    tick={{ fill: '#9aabbd', fontSize: 10 }}
                    axisLine={{ stroke: '#34495c' }}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fill: '#8193a7', fontSize: 10 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      background: '#101e2d',
                      border: '1px solid #31534f',
                      borderRadius: 8,
                      color: '#e8f0f7',
                    }}
                    formatter={(value) => [
                      `${Number(value).toFixed(3)}${metric.suffix}`,
                      metric.label,
                    ]}
                  />
                  <Bar dataKey="value" fill="#78d8c8" radius={[5, 5, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </article>
        )
      })}
    </div>
  )
}

export default ModelComparisonCharts