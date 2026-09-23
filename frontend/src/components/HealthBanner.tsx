import type { HealthReport } from '../types'

interface HealthBannerProps {
  health: HealthReport | null
  error: string
  probing: boolean
  onRetry: () => void
}

const CHECK_ORDER = ['postgres', 'milvus']

export default function HealthBanner({ health, error, probing, onRetry }: HealthBannerProps) {
  if (!probing && !error && health?.status === 'ok') return null

  const failed = health
    ? CHECK_ORDER.some((key) => health.checks[key] && !health.checks[key].ok)
    : Boolean(error)
  const checking = probing && !health && !error

  return (
    <div className={failed ? 'health-banner error' : 'health-banner'}>
      <div className="health-banner-title">
        {checking ? '正在检查后端依赖…' : failed ? '后端依赖异常' : '后端依赖检查中…'}
      </div>
      {error && <div className="health-check-msg">{error}</div>}
      {health &&
        CHECK_ORDER.filter((key) => health.checks[key]).map((key) => {
          const check = health.checks[key]
          const label = health.labels?.[key] ?? key
          const latency =
            check.latency_ms != null ? `（${Math.round(check.latency_ms)} ms）` : ''
          return (
            <div className="health-check" key={key}>
              <span className={check.ok ? 'health-dot ok' : 'health-dot'} />
              <span className="health-check-name">{label}</span>
              <span className="health-check-msg">
                {check.ok ? '正常' : check.message}
                {latency}
              </span>
            </div>
          )
        })}
      <div className="health-banner-actions">
        <button type="button" className="btn ghost" onClick={onRetry} disabled={probing}>
          {probing ? '检查中…' : '重新检查'}
        </button>
      </div>
    </div>
  )
}
