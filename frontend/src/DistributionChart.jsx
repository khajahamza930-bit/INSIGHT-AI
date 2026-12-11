import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

function DistributionChart({ data }) {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} margin={{ top: 12, right: 8, left: -18, bottom: 0 }}>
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
  )
}

export default DistributionChart