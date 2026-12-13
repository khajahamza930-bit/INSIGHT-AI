import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

function FeatureImportanceChart({ featureImportance = [] }) {
  const data = [...featureImportance]
    .filter((item) => (
      item &&
      typeof item.feature === 'string' &&
      Number.isFinite(Number(item.percentage)) &&
      Number(item.percentage) >= 0
    ))
    .sort((a, b) => Number(b.percentage) - Number(a.percentage))

  if (data.length === 0) {
    return null
  }

  return (
    <section className="feature-importance-panel">
      <div className="feature-importance-heading">
        <div>
          <span className="feature-importance-eyebrow">MODEL EXPLAINABILITY</span>
          <h4>What influences this model?</h4>
          <p>Features with higher importance contributed more to the model's learned predictions.</p>
        </div>
        <span className="feature-importance-count">{data.length} features</span>
      </div>

      <div className="feature-importance-chart">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={data}
            layout="vertical"
            margin={{ top: 4, right: 28, left: 12, bottom: 4 }}
          >
            <CartesianGrid stroke="#26394b" strokeDasharray="3 3" horizontal={false} />
            <XAxis
              type="number"
              domain={[0, 'auto']}
              tickFormatter={(value) => `${value}%`}
              tick={{ fill: '#8193a7', fontSize: 10 }}
              axisLine={{ stroke: '#34495c' }}
              tickLine={false}
            />
            <YAxis
              type="category"
              dataKey="feature"
              width={155}
              tick={{ fill: '#aab9c9', fontSize: 10 }}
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
                `${Number(value).toFixed(2)}%`,
                'Relative importance',
              ]}
              labelFormatter={(label) => String(label)}
            />
            <Bar
              dataKey="percentage"
              fill="#78d8c8"
              radius={[0, 5, 5, 0]}
              maxBarSize={22}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <p className="feature-importance-note">
        Importance describes model influence, not causation. Percentages are
        calculated across all transformed features, so the displayed top features
        may total less than 100%.
      </p>
    </section>
  )
}

export default FeatureImportanceChart
