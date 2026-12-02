import { useCallback, useEffect, useMemo, useState, type CSSProperties, type ReactNode } from 'react'
import {
  Activity,
  ArrowDownRight,
  ArrowRight,
  ChevronDown,
  Compass,
  Crosshair,
  Fingerprint,
  FlaskConical,
  LoaderCircle,
  Network,
  RotateCcw,
  ScanSearch,
  ShieldAlert,
  Sparkles,
} from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  type TooltipContentProps,
} from 'recharts'
import './App.css'
import { getModelColor, heatColor, PALETTE, textOn } from './theme'

type RoomId = 'control' | 'evidence' | 'trials' | 'unknown' | 'interrogation'
type Family = { name: string; count: number }
type Metric = {
  model: string
  accuracy: number
  precision: number
  recall: number
  f1: number
  roc_auc: number
  false_alarm: number
  recall_at_1pct_fpr: number
}
type HiddenResult = {
  model: string
  hidden_family: string
  recall_unseen: number
  recall_A: number
  loss_vs_A: number
  n_unseen_test: number
  is_group: boolean
}
type FeatureInfo = {
  feature: string
  group: string
  label: string
  description: string
  kind: string
}
type HiddenFamilyRun = {
  family: string
  model: string
  recall_A: number
  recall_unseen: number
  loss: number
  n_unseen_test: number
  is_group: boolean
}
type NeighborAnalysis = {
  family: string
  share_of_neighbours_that_are_normal: number
  mean_unseen_recall: number
}
type HiddenFamilyAnalysis = {
  results: HiddenFamilyRun[]
  neighbors: NeighborAnalysis[]
}
type DashboardData = {
  summary: {
    rows: number
    input_features: number
    attack_share: number
    train_rows: number
    test_rows: number
    seed: number
    families: Record<string, number>
    best_model_f1: string
    best_f1: number
  }
  models: string[]
  metrics: Metric[]
  hiddenResults: HiddenResult[]
  familyRecall: { family: string; rows: number; mean: number; models: Record<string, number> }[]
  featureImportance: { feature: string; xgb_importance: number }[]
  families: Family[]
}
type CaseData = {
  caseId: number
  family: string
  label: number
  features: Record<string, string | number>
}
type Prediction = {
  model: string
  label: number
  score: number
  scoreKind: string
}
type EvidenceData = {
  family: string
  feature: string
  rows: number
  share: number
  knownRecall: Record<string, number | null>
  distribution: {
    kind: 'numeric' | 'category'
    bins?: number[]
    categories?: string[]
    series: { name: string; values: number[] | Record<string, number> }[]
  }
}
type FeatureBundle = { features: FeatureInfo[]; categoricalOptions: Record<string, string[]> }

const MODEL_SHORT: Record<string, string> = {
  'Logistic Regression': 'Logistic',
  SVM: 'SVM',
  'Random Forest': 'RF',
  XGBoost: 'XGBoost',
}
const MODEL_SUBTITLES: Record<string, string> = {
  'Logistic Regression': 'Linear',
  SVM: 'Kernel',
  'Random Forest': 'Bagged trees',
  XGBoost: 'Boosted trees',
}
const ROOMS: { id: RoomId; title: string; icon: LucideIcon }[] = [
  { id: 'control', title: 'Overview', icon: Compass },
  { id: 'evidence', title: 'Dataset', icon: Network },
  { id: 'trials', title: 'Model comparison', icon: FlaskConical },
  { id: 'unknown', title: 'Hidden-family test', icon: ScanSearch },
  { id: 'interrogation', title: 'Try a connection', icon: Crosshair },
]
function roomFromHash(): RoomId {
  const hashRoom = window.location.hash.replace(/^#\/?/, '')
  return ROOMS.find(({ id }) => id === hashRoom)?.id ?? 'control'
}

const FAMILIES: Record<string, { what: string }> = {
  Normal: {
    what: 'Ordinary communication such as web browsing, file transfers, and DNS requests.',
  },
  Exploits: {
    what: 'An exploit uses a software or service vulnerability to gain unauthorized access or execute commands.',
  },
  Fuzzers: {
    what: 'Fuzzing sends malformed or unexpected inputs to expose software weaknesses.',
  },
  Reconnaissance: {
    what: 'Reconnaissance probes a target to identify devices, services, ports, and weaknesses.',
  },
  Generic: {
    what: 'Generic covers attacks against cryptographic or authentication mechanisms in UNSW-NB15.',
  },
  DoS: {
    what: 'A denial-of-service attack overwhelms a service and blocks legitimate access.',
  },
  Analysis: {
    what: 'Analysis includes activities such as port scanning, spam, and web-application probes.',
  },
  Backdoor: {
    what: 'A backdoor bypasses normal security controls to preserve unauthorized access.',
  },
  Shellcode: {
    what: 'Shellcode is machine code delivered to execute commands on a target.',
  },
  Worms: {
    what: 'Worms are malware that replicate and spread between computers.',
  },
}
const KEY_FEATURES = ['proto', 'service', 'dur', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'sttl', 'dttl', 'rate']
const FEATURE_LABELS: Record<string, string> = {
  proto: 'Protocol',
  service: 'Service',
  dur: 'Duration',
  spkts: 'Packets sent',
  dpkts: 'Packets received',
  sbytes: 'Bytes sent',
  dbytes: 'Bytes received',
  sttl: 'Source TTL',
  dttl: 'Destination TTL',
  rate: 'Packet rate',
}
const OVERVIEW_DESCRIPTION =
  'Four models are evaluated on a held-out test set; the hidden-family test withholds one attack family from training.'

type CardVariant = 'data' | 'danger' | 'tool' | 'model'
type CardElement = 'div' | 'article' | 'details'

function Card({
  as: Element = 'div',
  variant = 'data',
  accent,
  className = '',
  children,
}: {
  as?: CardElement
  variant?: CardVariant
  accent?: string
  className?: string
  children: ReactNode
}) {
  const accentStyle: CSSProperties | undefined = accent
    ? variant === 'model' ? { borderLeftColor: accent } : { borderTopColor: accent }
    : undefined

  return <Element className={`card card-${variant}${className ? ` ${className}` : ''}`} style={accentStyle}>{children}</Element>
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = body?.detail
    throw new Error(typeof detail === 'string' ? detail : `Request failed (${response.status})`)
  }
  return response.json() as Promise<T>
}

type NumberFormat = 'count' | 'rate' | 'score' | 'points'

function formatNumber(value: number, kind: NumberFormat): string {
  const options: Intl.NumberFormatOptions = kind === 'count'
    ? { maximumFractionDigits: 0 }
    : kind === 'rate'
      ? { style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1 }
      : kind === 'score'
        ? { minimumFractionDigits: 3, maximumFractionDigits: 3 }
        : { minimumFractionDigits: 1, maximumFractionDigits: 1 }
  return new Intl.NumberFormat('en-US', options).format(value)
}

const number = (value: number, _digits = 0) => formatNumber(value, 'count')
const percent = (value: number, _digits = 1) => formatNumber(value, 'rate')
const score = (value: number) => formatNumber(value, 'score')
const points = (value: number) => formatNumber(value * 100, 'points')

type ChartSeries = { key: string; label: string; color: string; colors?: string[] }

function ChartLegend({
  items, activeItem, onItemHover,
}: {
  items: ChartSeries[]
  activeItem: string | null
  onItemHover: (key: string | null) => void
}) {
  return (
    <div className="chart-legend" role="group" aria-label="Chart series">
      {items.map((item) => (
        <button
          className={`chart-legend-item${activeItem === item.key ? ' is-active' : ''}`}
          type="button"
          key={item.key}
          aria-label={`Highlight ${item.label} series`}
          onMouseEnter={() => onItemHover(item.key)}
          onMouseLeave={() => onItemHover(null)}
          onFocus={() => onItemHover(item.key)}
          onBlur={() => onItemHover(null)}
        >
          <span
            className={`chart-legend-dot${item.colors ? ' is-multicolor' : ''}`}
            style={item.colors
              ? { background: `linear-gradient(90deg, ${item.colors.join(', ')})` }
              : { backgroundColor: item.color }}
            aria-hidden="true"
          />
          <span>{item.label}</span>
        </button>
      ))}
    </div>
  )
}

type ChartTooltipProps = {
  active?: boolean
  payload?: TooltipContentProps<number, string>['payload']
  label?: TooltipContentProps<number, string>['label']
  formatValue?: (value: number, name: string) => string
}

function ChartTooltip({ active, payload, label, formatValue = (value) => number(value) }: ChartTooltipProps) {
  if (!active || !payload?.length) return null

  return (
    <div className="chart-tooltip">
      {label !== undefined && <div className="chart-tooltip-label">{label}</div>}
      {payload.filter((entry) => entry.value !== undefined).map((entry, index) => {
        const name = String(entry.name ?? '')
        const color = entry.color ?? entry.fill ?? entry.stroke ?? PALETTE.light.normal
        return (
          <div className="chart-tooltip-row" key={`${name}-${index}`}>
            <span className="chart-tooltip-dot" style={{ backgroundColor: color }} aria-hidden="true" />
            <span>{name}</span>
            <b>{formatValue(Number(entry.value), name)}</b>
          </div>
        )
      })}
    </div>
  )
}

function seriesOpacity(activeItem: string | null, seriesKey: string): number {
  return activeItem && activeItem !== seriesKey ? 0.4 : 1
}

type RecallChartPoint = { model: string; label: string; known: number; hidden: number }

function KnownHiddenRecallChart({
  rows, models, dark, activeItem, onItemHover, areaClassName, ariaLabel,
}: {
  rows: RecallChartPoint[]
  models: string[]
  dark: boolean
  activeItem: string | null
  onItemHover: (key: string | null) => void
  areaClassName: string
  ariaLabel: string
}) {
  const hiddenColor = dark ? PALETTE.dark.hidden : PALETTE.light.hidden
  const modelColors = models.map((model) => getModelColor(model, dark))
  return (
    <>
      <ChartLegend
        items={[
          {
            key: 'known',
            label: 'Known family',
            color: 'var(--chart-known)',
            colors: ['var(--chart-known)', ...modelColors],
          },
          { key: 'hidden', label: 'Hidden family', color: hiddenColor },
        ]}
        activeItem={activeItem}
        onItemHover={onItemHover}
      />
      <div className={`chart-area ${areaClassName}`} role="img" aria-label={ariaLabel}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} margin={{ top: 26, right: 24, left: 12, bottom: 18 }} barGap={6} barCategoryGap="30%">
            <CartesianGrid stroke={dark ? 'var(--chart-grid-dark)' : 'var(--chart-grid)'} strokeWidth={1} vertical={false} />
            <XAxis dataKey="label" interval={0} tickLine={false} axisLine={false} tick={{ fill: 'var(--chart-axis)', fontSize: 12 }} />
            <YAxis domain={[0, 1]} tickFormatter={percent} tickLine={false} axisLine={false} tick={{ fill: 'var(--chart-axis)', fontSize: 12 }} />
            <Tooltip content={<ChartTooltip formatValue={(value) => percent(value)} />} />
            <Bar
              dataKey="known"
              name="Known family"
              fill="var(--chart-known)"
              fillOpacity={seriesOpacity(activeItem, 'known')}
              radius={[4, 4, 0, 0]}
              barSize={28}
              animationDuration={600}
              animationEasing="ease-out"
            >
              {rows.map((row) => <Cell key={row.model} fill={getModelColor(row.model, dark)} />)}
              <LabelList dataKey="known" position="top" formatter={(value) => percent(Number(value))} fill="var(--chart-axis)" fontSize={11} />
            </Bar>
            <Bar
              dataKey="hidden"
              name="Hidden family"
              fill={hiddenColor}
              fillOpacity={seriesOpacity(activeItem, 'hidden')}
              radius={[4, 4, 0, 0]}
              barSize={28}
              animationDuration={600}
              animationEasing="ease-out"
            >
              <LabelList dataKey="hidden" position="top" formatter={(value) => percent(Number(value))} fill="var(--chart-axis)" fontSize={11} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </>
  )
}

function logScaleTickLabels(bins: number[], formatLabel: (value: number) => string): string[] {
  if (!bins.length) return []
  const values = bins.map((bin) => Math.max(0, Math.expm1(bin)))
  const uniqueIndices: number[] = []
  const labels = new Set<string>()
  values.forEach((value, index) => {
    const label = formatLabel(value)
    if (labels.has(label)) return
    labels.add(label)
    uniqueIndices.push(index)
  })

  const tickCount = Math.min(6, uniqueIndices.length)
  return Array.from({ length: tickCount }, (_, tickIndex) => {
    const uniqueIndex = tickCount === 1
      ? 0
      : Math.round(tickIndex * (uniqueIndices.length - 1) / (tickCount - 1))
    return formatLabel(values[uniqueIndices[uniqueIndex]])
  })
}

function App() {
  const [room, setRoom] = useState<RoomId>(() => roomFromHash())
  const [data, setData] = useState<DashboardData | null>(null)
  const [featureBundle, setFeatureBundle] = useState<FeatureBundle | null>(null)
  const [hiddenAnalysis, setHiddenAnalysis] = useState<HiddenFamilyAnalysis | null>(null)
  const [error, setError] = useState('')
  const [family, setFamily] = useState('Fuzzers')
  const [hiddenFamily, setHiddenFamily] = useState('Fuzzers')
  const [evidenceFeature, setEvidenceFeature] = useState('sttl')
  const [evidence, setEvidence] = useState<EvidenceData | null>(null)
  const [budget, setBudget] = useState(1)
  const [budgetData, setBudgetData] = useState<{ models: { model: string; recall: number }[] } | null>(null)
  const [trialModel, setTrialModel] = useState('XGBoost')
  const [caseData, setCaseData] = useState<CaseData | null>(null)
  const [caseFeatures, setCaseFeatures] = useState<Record<string, string | number>>({})
  const [caseFilter, setCaseFilter] = useState('Fuzzers')
  const [selectedModel, setSelectedModel] = useState('XGBoost')
  const [prediction, setPrediction] = useState<Prediction[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [predictionError, setPredictionError] = useState('')

  const navigateRoom = useCallback((nextRoom: RoomId) => {
    setRoom(nextRoom)
    if (window.location.hash !== `#/${nextRoom}`) window.location.hash = `/${nextRoom}`
  }, [])

  useEffect(() => {
    function syncRoomFromHash() {
      const nextRoom = roomFromHash()
      setRoom(nextRoom)
      if (window.location.hash !== `#/${nextRoom}`) {
        window.history.replaceState(null, '', `${window.location.pathname}${window.location.search}#/${nextRoom}`)
      }
    }
    syncRoomFromHash()
    window.addEventListener('hashchange', syncRoomFromHash)
    return () => window.removeEventListener('hashchange', syncRoomFromHash)
  }, [])

  const loadCase = useCallback(async (filter: string) => {
    setPredictionError('')
    setPrediction(null)
    try {
      const hardFuzzers = filter === 'Hard Fuzzers'
      const endpoint = hardFuzzers
        ? '/api/cases/hard-fuzzers'
        : `/api/cases/random?family=${encodeURIComponent(filter)}`
      const next = await request<CaseData>(endpoint)
      setCaseData(next)
      setCaseFeatures(next.features)
      setCaseFilter(hardFuzzers ? 'Fuzzers' : filter)
    } catch (cause) {
      setPredictionError(cause instanceof Error ? cause.message : 'Could not load a sample connection.')
      throw cause
    }
  }, [])

  useEffect(() => {
    let active = true
    Promise.all([
      request<DashboardData>('/api/dashboard'),
      request<FeatureBundle>('/api/features'),
      request<HiddenFamilyAnalysis>('/api/hidden-family-analysis'),
    ])
      .then(async ([dashboard, features, analysis]) => {
        if (!active) return
        setData(dashboard)
        setFeatureBundle(features)
        setHiddenAnalysis(analysis)
        setHiddenFamily(
          dashboard.hiddenResults.find((row) => row.hidden_family === 'Fuzzers')?.hidden_family ??
            dashboard.hiddenResults.find((row) => !row.is_group)?.hidden_family ??
            'Fuzzers',
        )
        setSelectedModel(dashboard.summary.best_model_f1)
        setTrialModel(dashboard.summary.best_model_f1)
        await loadCase('Fuzzers')
      })
      .catch((cause: unknown) => {
        if (active) setError(cause instanceof Error ? cause.message : 'Could not load dashboard data.')
      })
    return () => {
      active = false
    }
  }, [loadCase])

  useEffect(() => {
    if (!data) return
    let active = true
    request<EvidenceData>(`/api/evidence?family=${encodeURIComponent(family)}&feature=${encodeURIComponent(evidenceFeature)}`)
      .then((value) => {
        if (active) setEvidence(value)
      })
      .catch((cause: unknown) => {
        if (active) setError(cause instanceof Error ? cause.message : 'Could not load evidence.')
      })
    return () => {
      active = false
    }
  }, [data, family, evidenceFeature])

  useEffect(() => {
    if (!data || room !== 'trials') return
    let active = true
    const timer = window.setTimeout(() => {
      request<{ models: { model: string; recall: number }[] }>(`/api/alarm-budget?budget=${budget / 100}`)
        .then((value) => {
          if (active) setBudgetData(value)
        })
        .catch((cause: unknown) => {
          if (active) setError(cause instanceof Error ? cause.message : 'Could not calculate the alarm budget.')
        })
    }, 140)
    return () => {
      active = false
      window.clearTimeout(timer)
    }
  }, [data, budget, room])

  async function submitPrediction() {
    setBusy(true)
    setPredictionError('')
    try {
      const result = await request<{ results: Prediction[] }>('/api/predict', {
        method: 'POST',
        body: JSON.stringify({ features: caseFeatures, selectedModel }),
      })
      setPrediction(result.results)
    } catch (cause) {
      setPredictionError(cause instanceof Error ? cause.message : 'Prediction failed.')
    } finally {
      setBusy(false)
    }
  }

  const loadCaseFromForm = useCallback((filter: string) => {
    void loadCase(filter).catch(() => undefined)
  }, [loadCase])

  if (error) {
    return (
      <main className="fatal-screen">
        <Card className="fatal-card">
          <div className="fatal-icon"><ShieldAlert size={25} /></div>
          <p className="eyebrow">Threat Archive · Connection error</p>
          <h1>Dashboard unavailable.</h1>
          <p>{error}</p>
          <p className="muted">Start the local API and frontend using the project instructions, then reload this page.</p>
          <button className="button button-dark" onClick={() => window.location.reload()}>Try again <RotateCcw size={15} /></button>
        </Card>
      </main>
    )
  }

  if (!data || !featureBundle || !hiddenAnalysis || !caseData) {
    return (
      <main className="loading-screen" aria-busy="true">
      <div className="loading-skeleton" aria-hidden="true">
        <span className="skeleton-title" />
        <span className="skeleton-copy" />
        <div className="skeleton-cards"><i /><i /><i /></div>
        <span className="skeleton-chart" />
      </div>
      <span role="status">Opening the research archive…</span>
      </main>
    )
  }

  return (
    <div className={`app-shell ${room === 'unknown' ? 'app-shell-dark' : ''}`}>
      <aside className="sidebar">
        <button className="brand" onClick={() => navigateRoom('control')} aria-label="Threat Archive home">
          <span className="brand-mark"><Fingerprint size={21} strokeWidth={1.7} /></span>
          <span className="brand-name">Threat Archive</span>
        </button>
        <div className="side-nav" role="navigation" aria-label="Dashboard rooms">
          {ROOMS.map(({ id, title, icon: Icon }) => (
            <button key={id} className={`nav-item nav-${id} ${room === id ? 'active' : ''}`} aria-current={room === id ? 'page' : undefined} onClick={() => navigateRoom(id)}>
              <span className="nav-icon"><Icon size={17} strokeWidth={1.8} /></span>
              <span className="nav-copy"><b>{title}</b></span>
            </button>
          ))}
        </div>
      </aside>

      <main className={`main-area ${room === 'unknown' ? 'main-area-dark' : ''}`}>
        <div className="content" key={room}>
          {room === 'control' && <ControlRoom data={data} analysis={hiddenAnalysis} onNavigate={navigateRoom} />}
          {room === 'evidence' && (
            <EvidenceRoom
              data={data}
              family={family}
              setFamily={setFamily}
              feature={evidenceFeature}
              setFeature={setEvidenceFeature}
              featureOptions={featureBundle.features}
              evidence={evidence}
              onNext={() => navigateRoom('trials')}
            />
          )}
          {room === 'trials' && (
            <TrialsRoom
              data={data}
              budget={budget}
              setBudget={setBudget}
              budgetData={budgetData}
              trialModel={trialModel}
              onNext={() => navigateRoom('unknown')}
            />
          )}
          {room === 'unknown' && (
            <UnknownRoom
              data={data}
              analysis={hiddenAnalysis}
              hiddenFamily={hiddenFamily}
              setHiddenFamily={setHiddenFamily}
              onNext={() => navigateRoom('interrogation')}
            />
          )}
          {room === 'interrogation' && (
            <InterrogationRoom
              data={data}
              featureBundle={featureBundle}
              caseData={caseData}
              caseFeatures={caseFeatures}
              setCaseFeatures={setCaseFeatures}
              caseFilter={caseFilter}
              setCaseFilter={setCaseFilter}
              prediction={prediction}
              setPrediction={setPrediction}
              predictionError={predictionError}
              busy={busy}
              loadCase={loadCaseFromForm}
              submitPrediction={submitPrediction}
            />
          )}
        </div>
      </main>
    </div>
  )
}

function PageIntro({ title, text }: { title: string; text: string }) {
  return (
    <div className="page-intro">
      <h1>{title}</h1>
      <p>{text}</p>
    </div>
  )
}

function SectionTitle({ title, detail }: { title: string; detail?: string }) {
  return (
    <div className="section-title">
      <div><h2>{title}</h2>{detail && <p>{detail}</p>}</div>
    </div>
  )
}

function averageLossByFamily(results: HiddenFamilyRun[]) {
  const grouped = new Map<string, number[]>()
  for (const result of results) {
    if (result.is_group) continue
    const losses = grouped.get(result.family) ?? []
    losses.push(result.loss)
    grouped.set(result.family, losses)
  }
  return [...grouped].map(([family, losses]) => ({
    family,
    average: losses.reduce((total, loss) => total + loss, 0) / losses.length,
  })).sort((left, right) => left.average - right.average)
}

function ControlRoom({ data, analysis, onNavigate }: {
  data: DashboardData
  analysis: HiddenFamilyAnalysis
  onNavigate: (room: RoomId) => void
}) {
  const best = data.metrics.find((row) => row.model === data.summary.best_model_f1)
  const familyLosses = averageLossByFamily(analysis.results)
  const hardest = familyLosses[familyLosses.length - 1]
  const nonHardestLosses = familyLosses.slice(0, -1).map((row) => row.average)
  const lossMinimum = nonHardestLosses.length ? Math.min(...nonHardestLosses) : null
  const lossMaximum = nonHardestLosses.length ? Math.max(...nonHardestLosses) : null
  const hardestRows = hardest
    ? analysis.results.filter((row) => row.family === hardest.family && !row.is_group)
    : []
  const hardestRecall = hardestRows.length
    ? hardestRows.reduce((total, row) => total + row.recall_unseen, 0) / hardestRows.length
    : null
  const hardestNeighborShare = analysis.neighbors.find((row) => row.family === hardest?.family)
    ?.share_of_neighbours_that_are_normal
  const hardestHiddenRows = hardest
    ? data.hiddenResults.filter((row) => row.hidden_family === hardest.family)
    : []
  const chartData = data.models.map((model) => {
    const metric = data.metrics.find((row) => row.model === model)
    const hiddenRow = hardestHiddenRows.find((row) => row.model === model)
    return {
      model,
      label: MODEL_SHORT[model],
      known: hiddenRow?.recall_A ?? metric?.recall ?? 0,
      hidden: hiddenRow?.recall_unseen ?? 0,
    }
  })
  const [activeOverviewSeries, setActiveOverviewSeries] = useState<string | null>(null)
  return (
    <>
      <PageIntro title="Detecting unseen network attacks" text={OVERVIEW_DESCRIPTION} />
      <Card variant="data" className="dataset-facts">
        {number(data.summary.rows)} connections · {number(data.summary.input_features)} measurements · {number(data.families.length - 1)} attack families + normal
      </Card>

      <div className="finding-grid" aria-label="Key findings">
        <Card as="article" variant="data" accent={PALETTE.accents.blue} className="finding-card finding-card-best">
          <span className="finding-icon finding-icon-blue"><Sparkles size={18} /></span>
          <span>Best known-family model</span>
          <strong className="finding-value-blue">{best?.model ?? 'Unavailable'}</strong>
          <small>{best ? `${percent(best.accuracy)} accuracy · F1 ${score(best.f1)}` : 'Metrics unavailable.'}</small>
        </Card>
        <Card as="article" variant="data" accent={PALETTE.accents.orange} className="finding-card finding-card-loss">
          <span className="finding-icon finding-icon-orange"><ArrowDownRight size={18} /></span>
          <span>Recall loss excluding the hardest family</span>
          <strong className="finding-value-orange">{lossMinimum !== null && lossMaximum !== null ? `${points(lossMinimum)} to ${points(lossMaximum)} points` : 'Unavailable'}</strong>
          <small>{hardest ? `Percentage-point range across other hidden families; excludes ${hardest.family}.` : 'Family comparison unavailable.'}</small>
        </Card>
        <Card as="article" variant="data" accent={PALETTE.accents.red} className="finding-card finding-card-hardest">
          <span className="finding-icon finding-icon-red"><Crosshair size={18} /></span>
          <span>Hardest hidden family · {hardest?.family ?? 'Unavailable'}</span>
          <strong className="finding-value-red">{hardestRecall !== null ? percent(hardestRecall) : 'Unavailable'} recall</strong>
          <small>{hardestNeighborShare !== undefined ? `${percent(hardestNeighborShare)} of nearest neighbours are normal.` : 'Neighbour comparison unavailable.'}</small>
        </Card>
      </div>
      <Card variant="data" className="chart-card overview-chart">
        <div className="chart-heading">
          <div><h3>Known-family versus hidden-family recall</h3><p className="chart-subtitle">{hardest ? `Recall by model for the known families and hidden family ${hardest.family}; rates are percentages.` : 'Recall by model; rates are percentages.'}</p></div>
        </div>
        <KnownHiddenRecallChart
          rows={chartData}
          models={data.models}
          dark={false}
          activeItem={activeOverviewSeries}
          onItemHover={setActiveOverviewSeries}
          areaClassName="chart-area-overview"
          ariaLabel={`Grouped bars comparing known-family and hidden-family recall by model; hardest hidden family ${hardest?.family ?? 'unavailable'}`}
        />
      </Card>
      <Card as="details" variant="data" className="glossary">
        <summary>Glossary</summary>
        <dl>
          <dt>False alarm</dt><dd>Normal traffic incorrectly labelled as an attack.</dd>
          <dt>Recall</dt><dd>The share of actual attacks the model detects.</dd>
          <dt>Precision</dt><dd>The share of traffic flagged as attacks that really is attack traffic.</dd>
          <dt>F1</dt><dd>A single score combining precision and recall using their harmonic mean.</dd>
          <dt>ROC-AUC</dt><dd>How well a model ranks attacks above normal traffic across classification thresholds.</dd>
          <dt>Zero-day</dt><dd>An attack exploiting a previously unknown vulnerability; this dataset test withholds attack families from training.</dd>
          <dt>Hidden family</dt><dd>An attack category deliberately withheld from training in the hidden-family test.</dd>
          <dt>TTL</dt><dd>Time-to-live, a packet field that limits how many network hops it can travel.</dd>
          <dt>Ensemble</dt><dd>A model that combines multiple learners to make a prediction.</dd>
          <dt>Threshold</dt><dd>The score cutoff above which a connection is labelled as an attack.</dd>
        </dl>
      </Card>
      <button className="button button-lime next-room" onClick={() => onNavigate('evidence')}>Next: Dataset <ArrowRight size={16} /></button>
    </>
  )
}

function EvidenceRoom({
  data, family, setFamily, feature, setFeature, featureOptions, evidence, onNext,
}: {
  data: DashboardData
  family: string
  setFamily: (value: string) => void
  feature: string
  setFeature: (value: string) => void
  featureOptions: FeatureInfo[]
  evidence: EvidenceData | null
  onNext: () => void
}) {
  const [activeSeries, setActiveSeries] = useState<string | null>(null)
  const selected = FAMILIES[family] ?? FAMILIES.Normal
  const selectedFeature = featureOptions.find((item) => item.feature === feature)
  const sortedFamilies = useMemo(
    () => [...data.families].sort((left, right) => right.count - left.count),
    [data.families],
  )
  const familyAxisMaximum = (Math.floor(Math.max(0, ...sortedFamilies.map((item) => item.count)) / 10000) + 1) * 10000
  const compactMeasurement = (value: number) => {
    if (value >= 10000) return `${number(value / 1000)}k`
    if (value >= 1000) return `${number(value / 1000, 1)}k`
    return number(value)
  }
  const distributionData = useMemo(() => {
    if (!evidence) return []
    if (evidence.distribution.kind === 'category') {
      return (evidence.distribution.categories ?? []).map((category) => ({
        label: category,
        Normal: (evidence.distribution.series[0].values as Record<string, number>)[category] ?? 0,
        Selected: (evidence.distribution.series[1].values as Record<string, number>)[category] ?? 0,
      }))
    }
    return (evidence.distribution.bins ?? []).map((bin, index) => ({
      label: compactMeasurement(Math.expm1(bin)),
      Normal: (evidence.distribution.series[0].values as number[])[index] ?? 0,
      Selected: (evidence.distribution.series[1].values as number[])[index] ?? 0,
    }))
  }, [evidence])
  const distributionTicks = useMemo(
    () => evidence?.distribution.kind === 'numeric'
      ? logScaleTickLabels(evidence.distribution.bins ?? [], compactMeasurement)
      : undefined,
    [evidence],
  )
  const recallRows = data.familyRecall.find((row) => row.family === family)
  return (
    <>
      <PageIntro title="Dataset" text="Each record describes a network connection. Attack-family labels and measurements characterize its traffic." />
      <Card variant="data" className="evidence-topline">
        <div className="evidence-total"><span>Dataset snapshot</span><b>{number(data.summary.rows)}</b><small>No duplicate rows.</small></div>
        <div className="evidence-split">
          <div><span className="split-color normal-color" /><b>{number(data.summary.families.Normal)}</b><small>Normal · {percent(1 - data.summary.attack_share)}</small></div>
          <div><span className="split-color attack-color" /><b>{number(data.summary.rows - data.summary.families.Normal)}</b><small>Attack · {percent(data.summary.attack_share)}</small></div>
        </div>
      </Card>
      <Card variant="data" className="chart-card">
        <div className="chart-heading">
          <div><h3>Connection counts by family</h3><p className="chart-subtitle">Number of dataset rows for each recorded traffic label.</p></div>
        </div>
        <div className="chart-area chart-area-family" role="img" aria-label="Horizontal bar chart showing connection counts for every dataset family">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={sortedFamilies} layout="vertical" margin={{ top: 2, right: 52, left: 10, bottom: 0 }}>
              <CartesianGrid stroke="var(--chart-grid)" strokeWidth={1} vertical={false} />
              <XAxis type="number" domain={[0, familyAxisMaximum]} tickFormatter={number} tickLine={false} axisLine={false} tick={{ fill: 'var(--chart-axis)', fontSize: 12 }} />
              <YAxis type="category" dataKey="name" width={118} tickLine={false} axisLine={false} tick={{ fill: 'var(--chart-axis)', fontSize: 12 }} />
              <Tooltip content={<ChartTooltip formatValue={(value) => `${number(value)} connections`} />} />
              <Bar dataKey="count" radius={[0, 4, 4, 0]} barSize={18} animationDuration={600} animationEasing="ease-out">
                {sortedFamilies.map((item) => {
                  const opacity = item.name === family ? 1 : item.name === 'Normal' ? 1 : 0.55
                  return (
                  <Cell
                    key={item.name}
                    fill={item.name === 'Normal' ? PALETTE.light.normal : PALETTE.light.hidden}
                    fillOpacity={opacity}
                  />
                  )
                })}
                <LabelList dataKey="count" position="right" formatter={(value) => number(Number(value))} fill="var(--chart-axis)" fontSize={12} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>
      <SectionTitle title="Attack-family profiles" detail="Select a family to view its description and known-family recall." />
      <div className="family-tabs">
        {data.families.map((item) => (
          <button className={`${family === item.name ? 'family-tab selected' : 'family-tab'} ${item.name === 'Normal' ? 'family-tab-normal' : 'family-tab-attack'}`} key={item.name} onClick={() => setFamily(item.name)} aria-pressed={family === item.name}>
            {item.name === 'Normal'
              ? <span className="tab-dot normal-dot" />
              : <span className="tab-dot" />}
            {item.name}<small>{number(item.count)}</small>
          </button>
        ))}
      </div>
      <div className="family-detail-grid">
        <Card as="article" variant="data" accent={family === 'Normal' ? PALETTE.accents.slate : PALETTE.accents.red} className="family-story">
          <h3>{family}</h3>
          <div className="family-share"><b>{evidence ? percent(evidence.share) : '—'}</b><span>of dataset</span></div>
          <p>{selected.what}</p>
          <div className="family-count-row"><b>{number(data.summary.families[family] ?? 0)}</b><span>connections · {evidence ? percent(evidence.share) : '—'} of dataset</span></div>
          {recallRows && (
            <div className="family-recall-bars" aria-label={`Known-family recall for ${family}`}>
              {data.models.map((model) => (
                <div key={model}><span>{MODEL_SHORT[model]}</span><i><b style={{ width: `${(recallRows.models[model] ?? 0) * 100}%`, background: getModelColor(model) }} /></i><small>{percent(recallRows.models[model] ?? 0)}</small></div>
              ))}
            </div>
          )}
        </Card>
        <Card as="article" variant="tool" className="chart-card feature-card">
          <div className="chart-heading">
            <div>
              <h3>Feature distribution by group</h3>
              <p className="chart-subtitle">
                {family} and normal traffic by {selectedFeature?.label ?? feature}; share (%) across {evidence?.distribution.kind === 'numeric' ? 'log1p values' : 'categories'}.
              </p>
            </div>
          </div>
          <label className="select-field">Choose a measurement
            <select value={feature} onChange={(event) => setFeature(event.target.value)}>
              {featureOptions.map((item) => <option value={item.feature} key={item.feature}>{FEATURE_LABELS[item.feature] ?? item.label} ({item.feature})</option>)}
            </select>
            <ChevronDown size={15} />
          </label>
          {selectedFeature && <p className="feature-description">{selectedFeature.description}</p>}
          <ChartLegend
            items={[
              { key: 'Normal', label: 'Normal traffic', color: PALETTE.light.normal },
              { key: 'Selected', label: family, color: family === 'Normal' ? 'var(--chart-neutral-light)' : PALETTE.light.hidden },
            ]}
            activeItem={activeSeries}
            onItemHover={setActiveSeries}
          />
          <div className="chart-area chart-area-distribution" role="img" aria-label={`Feature distribution for ${selectedFeature?.label ?? feature}, comparing ${family} traffic with normal traffic`}>
            {evidence ? (
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={distributionData} margin={{ top: 10, right: 40, left: 10, bottom: 18 }}>
                  <CartesianGrid stroke="var(--chart-grid)" strokeWidth={1} vertical={false} />
                  <XAxis
                    dataKey="label"
                    ticks={distributionTicks}
                    allowDuplicatedCategory={false}
                    tickLine={false}
                    axisLine={false}
                    tick={{ fill: 'var(--chart-axis)', fontSize: 12 }}
                    interval={distributionTicks ? 0 : 'preserveStartEnd'}
                  />
                  <YAxis tickFormatter={percent} tickLine={false} axisLine={false} tick={{ fill: 'var(--chart-axis)', fontSize: 12 }} />
                  <Tooltip content={<ChartTooltip formatValue={(value) => percent(value)} />} />
                  <Area type="linear" dataKey="Normal" fill={PALETTE.light.normal} fillOpacity={0.25} stroke="none" isAnimationActive={false} />
                  <Area type="linear" dataKey="Selected" fill={family === 'Normal' ? 'var(--chart-neutral-light)' : PALETTE.light.hidden} fillOpacity={0.25} stroke="none" isAnimationActive={false} />
                  <Line type="monotone" dataKey="Normal" stroke={PALETTE.light.normal} strokeOpacity={seriesOpacity(activeSeries, 'Normal')} dot={false} strokeWidth={2.5} animationDuration={600} animationEasing="ease-out" />
                  <Line type="monotone" dataKey="Selected" name={family} stroke={family === 'Normal' ? 'var(--chart-neutral-light)' : PALETTE.light.hidden} strokeOpacity={seriesOpacity(activeSeries, 'Selected')} dot={false} strokeWidth={3} animationDuration={600} animationEasing="ease-out" />
                </ComposedChart>
              </ResponsiveContainer>
            ) : <div className="chart-loading"><LoaderCircle className="spin" size={20} /></div>}
          </div>
        </Card>
      </div>
      <button className="button button-lime next-room" onClick={onNext}>Next: compare the models <ArrowRight size={16} /></button>
    </>
  )
}

function TrialsRoom({
  data, budget, setBudget, budgetData, trialModel, onNext,
}: {
  data: DashboardData
  budget: number
  setBudget: (value: number) => void
  budgetData: { models: { model: string; recall: number }[] } | null
  trialModel: string
  onNext: () => void
}) {
  const [activeSeries, setActiveSeries] = useState<string | null>(null)
  const rows = data.metrics.filter((row) => data.models.includes(row.model))
  const chartData = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'].map((metricName) => ({
    metric: metricName,
    ...Object.fromEntries(rows.map((row) => [
      row.model,
      metricName === 'Accuracy' ? row.accuracy
        : metricName === 'Precision' ? row.precision
          : metricName === 'Recall' ? row.recall
            : metricName === 'F1' ? row.f1
              : row.roc_auc,
    ])),
  }))
  const metricFields = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'] as const
  const leadingModels = new Set(['XGBoost', 'Random Forest'])
  const leadingPairCoversMetrics = rows.length > 0
    && [...leadingModels].every((model) => rows.some((row) => row.model === model))
    && metricFields.every((field) => {
      const maximum = Math.max(...rows.map((row) => row[field]))
      return rows.filter((row) => row[field] === maximum).every((row) => leadingModels.has(row.model))
    })
  const lowestFalseAlarm = rows.reduce<Metric | undefined>(
    (lowest, row) => !lowest || row.false_alarm < lowest.false_alarm ? row : lowest,
    undefined,
  )
  return (
    <>
      <PageIntro title="Model comparison" text="Four models are evaluated on held-out connections across accuracy, precision, recall, F1, and ROC-AUC." />
      <div className="model-card-grid">
        {rows.map((row, index) => (
          <Card as="article" variant="model" accent={getModelColor(row.model)} className={`model-card ${trialModel === row.model ? 'model-selected' : ''}`} key={row.model}>
            <div className="model-card-top">
              <span>Model {index + 1}</span>
              {row.model === data.summary.best_model_f1 && <span className="best-pill"><Sparkles size={11} /> Top F1</span>}
              <span className="model-symbol" style={{ color: getModelColor(row.model) }}>{row.model === 'XGBoost' ? <Sparkles size={16} /> : <Activity size={16} />}</span>
            </div>
            <span className="model-dot model-card-dot" style={{ background: getModelColor(row.model) }} />
            <b>{row.model}</b><small>{MODEL_SUBTITLES[row.model]}</small>
            <strong style={{ color: getModelColor(row.model) }}>{score(row.f1)}</strong><span className="model-metric-label">F1 score</span>
            <div className="model-metric-chips">
              <span title="Accuracy" aria-label={`Accuracy ${percent(row.accuracy)}`}>A {percent(row.accuracy)}</span>
              <span title="Precision" aria-label={`Precision ${percent(row.precision)}`}>P {percent(row.precision)}</span>
              <span title="Recall" aria-label={`Recall ${percent(row.recall)}`}>R {percent(row.recall)}</span>
              <span title="ROC-AUC" aria-label={`ROC-AUC ${score(row.roc_auc)}`}>AUC {score(row.roc_auc)}</span>
              <span title="False alarm" aria-label={`False alarm ${percent(row.false_alarm)}`}>F {percent(row.false_alarm)}</span>
            </div>
          </Card>
        ))}
      </div>
      <div className="two-col-section">
        <Card as="article" variant="data" className="chart-card">
          <div className="chart-heading"><div><h3>Model performance metrics</h3><p className="chart-subtitle">Five metrics; axis starts at 0.5.</p></div></div>
          <ChartLegend
            items={data.models.map((model) => ({ key: model, label: MODEL_SHORT[model], color: getModelColor(model) }))}
            activeItem={activeSeries}
            onItemHover={setActiveSeries}
          />
          <div className="chart-area chart-area-medium trial-metrics-scroll" role="img" aria-label={`Grouped bars comparing five metrics for ${data.models.length} models, from 0.5 to 1.0`}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 12, right: 24, left: 12, bottom: 18 }} barGap="18%" barCategoryGap="24%">
                <CartesianGrid stroke="var(--chart-grid)" strokeWidth={1} vertical={false} />
                <XAxis dataKey="metric" interval={0} tickLine={false} axisLine={false} tick={{ fill: 'var(--chart-axis)', fontSize: 12 }} />
                <YAxis domain={[0.5, 1]} ticks={[0.5, 0.6, 0.7, 0.8, 0.9, 1]} tickFormatter={score} tickLine={false} axisLine={false} tick={{ fill: 'var(--chart-axis)', fontSize: 12 }} />
                <Tooltip content={<ChartTooltip formatValue={(value) => score(value)} />} />
                {data.models.map((model) => (
                  <Bar key={model} dataKey={model} name={MODEL_SHORT[model]} fill={getModelColor(model)} fillOpacity={seriesOpacity(activeSeries, model)} radius={[4, 4, 0, 0]} barSize={20} animationDuration={600} animationEasing="ease-out" />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
          {leadingPairCoversMetrics && lowestFalseAlarm && (
            <Interpretation>
              XGBoost and Random Forest lead on every metric; {lowestFalseAlarm.model} has the lowest false-alarm rate ({percent(lowestFalseAlarm.false_alarm)}).
            </Interpretation>
          )}
        </Card>
        <Card as="article" variant="tool" className="budget-card">
          <h3>False-alarm budget</h3>
          <p>Adjust the allowed false-alarm rate to compare model recall.</p>
          <div className="budget-control"><span>False alarm budget</span><b>{percent(budget / 100)}</b></div>
          <input className="budget-slider" aria-label="False alarm budget" type="range" min="0.5" max="20" step="0.5" value={budget} onChange={(event) => setBudget(Number(event.target.value))} />
          <div className="range-labels"><span>Strict · 0.5%</span><span>Permissive · 20.0%</span></div>
          <div className="budget-results">
            {rows.map((row) => {
              const value = budgetData?.models.find((entry) => entry.model === row.model)?.recall
              const barValue = value ?? 0
              return (
                <div className="budget-result-row" key={row.model}>
                  <span className="model-dot" style={{ background: getModelColor(row.model) }} />
                  <span>{MODEL_SHORT[row.model]}</span>
                  <div className="budget-bar-track" aria-label={`${MODEL_SHORT[row.model]} recall ${percent(barValue)}`}>
                    <span style={{ width: `${Math.max(0, Math.min(100, barValue * 100))}%`, background: getModelColor(row.model) }} />
                  </div>
                  <b>{value === undefined ? '…' : percent(value)}</b>
                </div>
              )
            })}
          </div>
          <small className="budget-foot">Attack recall at a threshold calibrated from the held-out normal traffic.</small>
        </Card>
      </div>
      <button className="button button-lime next-room" onClick={onNext}>Next: Hidden-family test <ArrowRight size={16} /></button>
    </>
  )
}

function Interpretation({ children }: { children: ReactNode }) {
  return <p className="interpretation"><b>Interpretation:</b> {children}</p>
}

function UnknownRoom({ data, analysis, hiddenFamily, setHiddenFamily, onNext }: {
  data: DashboardData
  analysis: HiddenFamilyAnalysis
  hiddenFamily: string
  setHiddenFamily: (value: string) => void
  onNext: () => void
}) {
  const [activeRecallSeries, setActiveRecallSeries] = useState<string | null>(null)
  const [activeLossSeries, setActiveLossSeries] = useState<string | null>(null)
  const selectedRows = data.hiddenResults.filter((row) => row.hidden_family === hiddenFamily)
  const recallChartData = data.models.map((model) => {
    const row = selectedRows.find((result) => result.model === model)
    return {
      model,
      label: MODEL_SHORT[model],
      known: row?.recall_A ?? 0,
      hidden: row?.recall_unseen ?? 0,
    }
  })
  const availableFamilies = useMemo(
    () => [...new Set(data.hiddenResults.map((row) => row.hidden_family))],
    [data.hiddenResults],
  )
  const matrix = useMemo(
    () => availableFamilies.map((family) => ({
      family,
      values: data.models.map((model) => data.hiddenResults.find(
        (row) => row.hidden_family === family && row.model === model,
      )?.recall_unseen ?? 0),
    })),
    [data, availableFamilies],
  )
  const average = selectedRows.length ? selectedRows.reduce((total, row) => total + row.recall_unseen, 0) / selectedRows.length : 0
  const families = [...new Set(analysis.results.map((row) => row.family))]
  const lossChartData = families.map((family) => {
    const point: Record<string, string | number> = { family: family.replace('+', ' + ') }
    for (const row of analysis.results.filter((item) => item.family === family)) {
      point[row.model] = row.loss
    }
    return point
  })
  const lossMaximumRaw = lossChartData.reduce((maximum, point) => {
    const values = data.models
      .map((model) => Number(point[model] ?? 0))
      .filter((value) => Number.isFinite(value))
    return Math.max(maximum, ...values)
  }, 0)
  const lossAxisMaximumPoints = Math.max(10, Math.ceil(lossMaximumRaw * 10) * 10)
  const lossAxisMaximum = lossAxisMaximumPoints / 100
  const lossAxisTicks = Array.from({ length: lossAxisMaximumPoints / 10 + 1 }, (_, index) => index / 10)
  const lossAverages = families.map((family) => {
    const rows = analysis.results.filter((row) => row.family === family)
    return { family, average: rows.reduce((total, row) => total + row.loss, 0) / rows.length }
  })
  const largestLoss = lossAverages.reduce((largest, current) =>
    current.average > largest.average ? current : largest,
  )
  const otherFamilyLosses = averageLossByFamily(analysis.results)
    .filter((row) => row.family !== hiddenFamily)
    .map((row) => row.average)
  const otherFamilyLossRange = otherFamilyLosses.length
    ? `${points(Math.min(...otherFamilyLosses))} to ${points(Math.max(...otherFamilyLosses))} percentage points`
    : 'unavailable'
  const maximumNormalShare = Math.max(
    ...analysis.neighbors.map((row) => row.share_of_neighbours_that_are_normal),
  )
  const maximumNormalFamily = analysis.neighbors.find(
    (row) => row.share_of_neighbours_that_are_normal === maximumNormalShare,
  )?.family
  const neighborChartData = analysis.neighbors.map((row) => ({
    family: row.family.replace('+', ' + '),
    share: row.share_of_neighbours_that_are_normal,
  })).sort((left, right) => right.share - left.share)
  const knownAverage = selectedRows.length
    ? selectedRows.reduce((total, row) => total + row.recall_A, 0) / selectedRows.length
    : 0
  const keyFinding = selectedRows.length
    ? `Hiding ${hiddenFamily.replace('+', ' + ')} lowers recall from ${percent(knownAverage)} to ${percent(average)} (n = ${number(selectedRows[0].n_unseen_test)}); other families lose ${otherFamilyLossRange} on average.`
    : 'No hidden-family test results are available for this selection.'

  return (
    <>
      <PageIntro title="Hidden-family test" text={keyFinding} />
      <Card variant="tool" className="hidden-toolbar">
        <div className="hidden-family-select">
          <label htmlFor="hidden-family">Hidden family</label>
          <span className="select-field hidden-select">
            <select id="hidden-family" value={hiddenFamily} onChange={(event) => setHiddenFamily(event.target.value)}>
              {availableFamilies.map((name) => <option key={name} value={name}>{name.replace('+', ' + ')}</option>)}
            </select>
            <ChevronDown size={15} />
          </span>
        </div>
      </Card>
      <Card variant="danger" className="chart-card">
        <div className="chart-heading"><div><h3>Known and hidden recall</h3><p className="chart-subtitle">Recall by model for {hiddenFamily.replace('+', ' + ')}; percentages of attack connections detected.</p></div></div>
        <KnownHiddenRecallChart
          rows={recallChartData}
          models={data.models}
          dark
          activeItem={activeRecallSeries}
          onItemHover={setActiveRecallSeries}
          areaClassName="chart-area-medium"
          ariaLabel={`Known-family versus hidden-family recall for each model when ${hiddenFamily} is withheld`}
        />
      </Card>

      <Card variant="danger" className="chart-card">
        <div className="chart-heading"><div><h3>Recall loss by hidden family</h3><p className="chart-subtitle">Known-family recall minus hidden-family recall by model, in percentage points.</p></div></div>
        <ChartLegend
          items={data.models.map((model) => ({ key: model, label: MODEL_SHORT[model], color: getModelColor(model, true) }))}
          activeItem={activeLossSeries}
          onItemHover={setActiveLossSeries}
        />
        <div className="chart-area chart-area-family" role="img" aria-label="Grouped bar chart showing recall loss for each model and hidden attack family">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={lossChartData} margin={{ top: 24, right: 24, left: 12, bottom: 36 }} barGap="18%" barCategoryGap="28%">
              <CartesianGrid stroke="var(--chart-grid-dark)" strokeWidth={1} vertical={false} />
              <XAxis dataKey="family" interval={0} angle={-18} textAnchor="end" height={52} tickLine={false} axisLine={false} tick={{ fill: 'var(--chart-axis)', fontSize: 12 }} />
              <YAxis domain={[0, lossAxisMaximum]} ticks={lossAxisTicks} tickFormatter={points} tickLine={false} axisLine={false} tick={{ fill: 'var(--chart-axis)', fontSize: 12 }} />
              <Tooltip content={<ChartTooltip formatValue={(value) => `${points(value)} points`} />} />
              {data.models.map((model) => (
                <Bar key={model} dataKey={model} fill={getModelColor(model, true)} fillOpacity={seriesOpacity(activeLossSeries, model)} radius={[4, 4, 0, 0]} barSize={22} animationDuration={600} animationEasing="ease-out">
                  <LabelList dataKey={model} position="top" formatter={(value) => Number(value) > 0.1 ? points(Number(value)) : ''} fill="var(--chart-axis)" fontSize={10} />
                </Bar>
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
        <Interpretation>Largest mean loss: {largestLoss.family.replace('+', ' + ')} ({points(largestLoss.average)} percentage points).</Interpretation>
      </Card>

      <Card variant="danger" className="chart-card">
        <div className="chart-heading"><div><h3>Normal nearest neighbors by family</h3><p className="chart-subtitle">Normal-traffic share among each hidden family's nearest neighbors, as percentages.</p></div></div>
        <div className="chart-area chart-area-medium" role="img" aria-label="Horizontal bar chart showing each hidden family's share of nearest neighbours that are normal traffic">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={neighborChartData} layout="vertical" margin={{ top: 4, right: 24, left: 14, bottom: 18 }}>
              <CartesianGrid stroke="var(--chart-grid-dark)" strokeWidth={1} vertical={false} />
                <XAxis type="number" domain={[0, 1]} tickFormatter={percent} tickLine={false} axisLine={false} tick={{ fill: 'var(--chart-axis)', fontSize: 12 }} />
                <YAxis type="category" dataKey="family" width={130} tickLine={false} axisLine={false} tick={{ fill: 'var(--chart-axis)', fontSize: 12 }} />
                <Tooltip content={<ChartTooltip formatValue={(value) => percent(value)} />} />
              <Bar dataKey="share" name="Normal nearest neighbours" radius={[0, 4, 4, 0]} barSize={22} animationDuration={600} animationEasing="ease-out">
                {neighborChartData.map((row) => (
                  <Cell key={row.family} fill={row.share === maximumNormalShare ? PALETTE.dark.hidden : PALETTE.dark.normal} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <Interpretation>{maximumNormalFamily?.replace('+', ' + ')} has {percent(maximumNormalShare)} normal nearest neighbors, increasing overlap with normal traffic.</Interpretation>
      </Card>

      <Card variant="danger" className="chart-card heatmap-card">
        <div className="chart-heading"><div><h3>Hidden-family recall matrix</h3><p className="chart-subtitle">Share of hidden-family test connections correctly identified by each model, as percentages.</p></div></div>
        <div className="heatmap-head"><span>Hidden family</span>{data.models.map((model) => <span key={model}>{MODEL_SHORT[model]}</span>)}</div>
        {matrix.map((row) => (
          <div className={`heatmap-row ${row.family === hiddenFamily ? 'heatmap-current' : ''}`} key={row.family}>
            <span className="heatmap-family">{row.family.replace('+', ' + ')}</span>
            {row.values.map((value, index) => (
              <span className="heat-cell" style={{ background: heatColor(value), color: textOn(heatColor(value)) }} key={`${row.family}-${index}`}>{percent(value, 0)}</span>
            ))}
          </div>
        ))}
        <div className="heat-legend"><span>0%</span><i aria-label="Red to yellow to green recall scale" /><span>100%</span></div>
        <p className="heatmap-footnote">The Analysis + Backdoor row combines both hidden families.</p>
      </Card>
      <button className="button button-lime next-room" onClick={onNext}>Next: interrogate a connection <ArrowRight size={16} /></button>
    </>
  )
}

function InterrogationRoom({
  data, featureBundle, caseData, caseFeatures, setCaseFeatures, caseFilter, setCaseFilter,
  prediction, setPrediction, predictionError, busy, loadCase, submitPrediction,
}: {
  data: DashboardData
  featureBundle: FeatureBundle
  caseData: CaseData
  caseFeatures: Record<string, string | number>
  setCaseFeatures: (value: Record<string, string | number>) => void
  setPrediction: (value: Prediction[] | null) => void
  caseFilter: string
  setCaseFilter: (value: string) => void
  prediction: Prediction[] | null
  predictionError: string
  busy: boolean
  loadCase: (filter: string) => void
  submitPrediction: () => Promise<void>
}) {
  const [allFeatures, setAllFeatures] = useState(false)
  const [revealedFor, setRevealedFor] = useState<{ caseId: number; edited: boolean } | null>(null)
  const visibleFeatures = allFeatures ? featureBundle.features.map((item) => item.feature) : KEY_FEATURES
  const featureMap = useMemo(() => new Map(featureBundle.features.map((item) => [item.feature, item])), [featureBundle])
  const edited = Object.keys(caseFeatures).some((key) => caseFeatures[key] !== caseData.features[key])
  const revealLabel = revealedFor?.caseId === caseData.caseId && revealedFor.edited === edited
  const attackVotes = prediction?.filter((item) => item.label === 1).length ?? 0
  const majorityLabel = attackVotes > data.models.length / 2
    ? 1
    : attackVotes < data.models.length / 2
      ? 0
      : null

  function updateFeature(key: string, value: string | number) {
    setCaseFeatures({ ...caseFeatures, [key]: value })
    setPrediction(null)
  }
  function resetToOriginal() {
    setCaseFeatures(caseData.features)
    setPrediction(null)
    setRevealedFor(null)
  }
  function renderInput(key: string) {
    const info = featureMap.get(key)
    if (!info) return null
    const categorical = ['proto', 'service', 'state'].includes(key)
    const value = caseFeatures[key] ?? ''
    return (
      <label className="feature-input" key={key}>
        <span>{FEATURE_LABELS[key] ?? info.label}<small>{key}</small></span>
        {categorical ? (
          <select value={String(value)} onChange={(event) => updateFeature(key, event.target.value)}>
            {(featureBundle.categoricalOptions[key] ?? [String(value)]).map((option) => <option key={option}>{option}</option>)}
            {!featureBundle.categoricalOptions[key]?.includes(String(value)) && <option>{String(value)}</option>}
          </select>
        ) : (
          <input type="number" min="0" step="any" value={String(value)} onChange={(event) => updateFeature(key, Number(event.target.value))} />
        )}
        <small className="feature-help" title={info.description}>{info.description}</small>
      </label>
    )
  }

  return (
    <>
      <PageIntro title="Try a connection" text="Inspect a held-out connection or edit its measurements before requesting model predictions." />
      <div className="case-toolbar">
        <div className="case-toolbar-left">
          <h3>Sample connection</h3>
          <div className="case-presets" aria-label="Connection sample shortcuts">
            <button className="button button-dark case-chip" onClick={() => loadCase('Normal')}><i className="case-chip-dot dot-normal" />Random normal</button>
            <button className="button button-dark case-chip" onClick={() => loadCase('Attack')}><i className="case-chip-dot dot-attack" />Random attack</button>
            <button className="button button-dark case-chip" onClick={() => loadCase('Hard Fuzzers')}><i className="case-chip-dot dot-fuzzers" />Hard Fuzzers case</button>
            <button className="reset-original" disabled={!edited} onClick={resetToOriginal}>Reset to original</button>
          </div>
        </div>
        <div className="case-actions">
          <label className="select-field"><select value={caseFilter} onChange={(event) => setCaseFilter(event.target.value)}>
            <option>Any</option><option value="Attack">Any attack family</option>{Object.keys(data.summary.families).map((name) => <option key={name}>{name}</option>)}
          </select><ChevronDown size={15} /></label>
          <button className="button button-dark" onClick={() => loadCase(caseFilter)}><RotateCcw size={15} /> Load example</button>
        </div>
      </div>
      <div className="interrogation-grid">
        <div className="interrogation-left">
          <Card variant="data" className="case-banner">
            <div className="case-id"><span>Connection</span><b>#{String(caseData.caseId).padStart(5, '0')}</b></div>
            <div className="case-truth">
              <span>Dataset label</span>
              <b className={revealLabel ? (caseData.label === 1 ? 'text-attack' : 'text-normal') : ''}>
                {edited ? 'Unverified' : revealLabel ? (caseData.label === 1 ? caseData.family : 'Normal') : 'Hidden'}
              </b>
              {!edited && (
                <button className="reveal-label" onClick={() => setRevealedFor(revealLabel ? null : { caseId: caseData.caseId, edited })}>
                  {revealLabel ? 'Hide label' : 'Reveal'}
                </button>
              )}
            </div>
          </Card>
          <SectionTitle title="Connection measurements" detail="Editing a value clears the original label." />
          <Card variant="tool" className="feature-panel">
            <div className="feature-grid">{visibleFeatures.map(renderInput)}</div>
            <button className="expand-features" onClick={() => setAllFeatures(!allFeatures)}>{allFeatures ? 'Show the key measurements' : `View all ${featureBundle.features.length} measurements`}<ChevronDown className={allFeatures ? 'rotate-icon' : ''} size={15} /></button>
          </Card>
        </div>
        <Card as="article" variant="tool" className="predict-panel verdict-panel">
          <div className="predict-panel-heading"><h3>Model predictions</h3></div>
          <div className="predict-controls">
            <button className="button button-lime predict-button" disabled={busy} onClick={() => void submitPrediction()}>{busy ? <LoaderCircle className="spin" size={16} /> : <Crosshair size={16} />}{busy ? 'Running…' : 'Run interrogation'}</button>
          </div>
          {predictionError && <Card variant="danger" className="inline-error"><ShieldAlert size={16} />{predictionError}</Card>}
          {prediction ? (
            <div className="all-verdicts">
              <p className="vote-summary">
                {attackVotes} of {data.models.length} models say Attack
                {revealLabel && (
                  <span className="label-agreement">
                    {majorityLabel === null
                      ? 'split vote'
                      : majorityLabel === caseData.label
                        ? 'matches the dataset label'
                        : 'differs from the dataset label'}
                  </span>
                )}
              </p>
              <div className="verdict-list">
                {prediction.map((item) => (
                  <Card as="article" variant="model" accent={getModelColor(item.model)} className="verdict-row-card" key={item.model}>
                    <div className="verdict-row">
                      <span className="verdict-row-model"><span className="model-dot" style={{ background: getModelColor(item.model) }} /><b>{item.model}</b></span>
                      <span className={`prediction-pill ${item.label === 1 ? 'pill-attack' : 'pill-normal'}`}>{item.label === 1 ? 'Attack' : 'Normal'}</span>
                      {item.scoreKind === 'probability' ? (
                        <span className="prediction-probability" role="img" aria-label={`${item.model} attack probability ${percent(item.score)}`}>
                          <i><b style={{ width: `${Math.max(0, Math.min(100, item.score * 100))}%` }} /></i>
                          <strong>{percent(item.score)}</strong>
                        </span>
                      ) : (
                        <span className="prediction-score"><span>Decision score</span><strong>{score(item.score)}</strong></span>
                      )}
                    </div>
                  </Card>
                ))}
              </div>
            </div>
          ) : !busy && !predictionError ? (
            <p className="verdict-placeholder">Run interrogation to see all four model results.</p>
          ) : null}
        </Card>
      </div>
    </>
  )
}

export default App
