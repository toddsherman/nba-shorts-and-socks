import React from 'react'
import { ArrowRight, Columns2, ExternalLink } from 'lucide-react'
import type { HistoricalEra, PreviewPlayer, SeasonSummary, StudyMode } from '../types'
import { ShortsSilhouette } from './ShortsSilhouette'
import { formatLicenseBadge, getPhotoSrc, sourcePlatformName } from '../utils/license'

interface EraCompareProps {
  seasons: SeasonSummary[]
  eras: HistoricalEra[]
  leftIdx: number
  rightIdx: number
  onChangeLeft: (idx: number) => void
  onChangeRight: (idx: number) => void
  unit: 'in' | 'cm'
  shortestIn: number
  longestIn: number
  studyMode?: StudyMode
}

const PRESETS: { label: string; y1: number; y2: number }[] = [
  { label: '1975 vs 2005 (Tube Socks vs Baggy Shorts)', y1: 1975, y2: 2005 },
  { label: '1946 vs 2005 (Inaugural vs Peak Baggy)', y1: 1946, y2: 2005 },
  { label: '1984 vs 1998 (Early MJ vs Last Dance)', y1: 1984, y2: 1997 },
  { label: '2006 vs 2026 (Peak Baggy vs Today)', y1: 2006, y2: 2026 },
]

export const EraCompare: React.FC<EraCompareProps> = ({
  seasons,
  eras,
  leftIdx,
  rightIdx,
  onChangeLeft,
  onChangeRight,
  unit,
  shortestIn,
  longestIn,
  studyMode = 'both',
}) => {
  const left = seasons[leftIdx] ?? seasons[0]
  const right = seasons[rightIdx] ?? seasons[seasons.length - 1]
  if (!left || !right) return null

  const getEraColor = (eraId: string) => eras.find((e) => e.id === eraId)?.color ?? '#b58a43'
  const fmtSigned = (v: number) =>
    unit === 'in' ? `${v >= 0 ? '+' : ''}${v.toFixed(1)}"` : `${v >= 0 ? '+' : ''}${(v * 2.54).toFixed(1)} cm`
  const deltaIn = right.mean_in - left.mean_in
  const sockDeltaIn = (right.sock?.mean_in ?? 0) - (left.sock?.mean_in ?? 0)

  const fmtLen = (v: number) => (unit === 'in' ? `${v.toFixed(1)}"` : `${(v * 2.54).toFixed(1)} cm`)

  const renderPreviewPanel = (seasonObj: SeasonSummary) => {
    const licensedPreviews: PreviewPlayer[] = (seasonObj.preview_players ?? [])
      .filter((p) => p.photo_licensed && Boolean(getPhotoSrc(p)))
      .slice(0, 4)

    if (licensedPreviews.length === 0) {
      return (
        <div className="flex h-full flex-col justify-between rounded-lg border border-line/90 bg-surface p-3.5 text-xs">
          <div>
            <div className="font-mono-num text-[10px] uppercase tracking-wider text-muted">
              Measured Offline · Open-License Policy
            </div>
            <p className="mt-1.5 leading-relaxed text-ink">
              All <strong className="text-ink">{seasonObj.n_players} shorts</strong>
              {seasonObj.sock ? (
                <>
                  {' '}
                  and <strong className="text-ocean">{seasonObj.sock.n_obs} sock</strong>
                </>
              ) : null}{' '}
              measurements for <strong className="text-brass">{seasonObj.season}</strong> are included in every
              chart and average, while unlicensed editorial photos are omitted from display.
            </p>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2 border-t border-line pt-2.5 font-mono-num text-[11px]">
            <div>
              <div className="text-[9.5px] uppercase text-muted">Shorts IQR</div>
              <div className="font-semibold text-brass">
                {fmtLen(seasonObj.q25_in)}–{fmtLen(seasonObj.q75_in)}
              </div>
            </div>
            <div>
              <div className="text-[9.5px] uppercase text-muted">Roster Sample</div>
              <div className="font-semibold text-ocean">
                {seasonObj.n_unique_players}
                {seasonObj.roster_total_players ? `/${seasonObj.roster_total_players}` : ''} players
              </div>
            </div>
          </div>
        </div>
      )
    }

    return (
      <div className="grid grid-cols-2 gap-2">
        {licensedPreviews.map((p) => {
          const src = getPhotoSrc(p)
          if (!src) return null
          const badge = formatLicenseBadge(p.license)
          const title = [p.artist, p.license, sourcePlatformName(p.source_url)].filter(Boolean).join(' · ')
          return (
            <div key={p.id} className="overflow-hidden rounded-lg border border-line bg-surface">
              <div className="relative">
                <img
                  src={src}
                  alt={p.player_name}
                  loading="lazy"
                  referrerPolicy="no-referrer"
                  onError={(e) => {
                    const img = e.currentTarget
                    if (p.image_url && img.src !== p.image_url) img.src = p.image_url
                  }}
                  className="h-28 w-full object-cover object-top"
                />
                {p.source_url ? (
                  <a
                    href={p.source_url}
                    target="_blank"
                    rel="noreferrer"
                    title={title}
                    className="absolute bottom-1 right-1 inline-flex items-center gap-0.5 rounded bg-surface/85 px-1.5 py-0.5 font-mono-num text-[8.5px] text-stone hover:text-stone"
                  >
                    {badge}
                    <ExternalLink className="h-2 w-2" />
                  </a>
                ) : (
                  <span className="absolute bottom-1 right-1 rounded bg-surface/85 px-1.5 py-0.5 font-mono-num text-[8.5px] text-stone">
                    {badge}
                  </span>
                )}
              </div>
              <div className="p-1.5 text-[11px]">
                <div className="truncate font-semibold text-ink">{p.player_name}</div>
                <div className="font-mono-num text-brass">
                  {p.height_display} · {unit === 'in' ? `${p.outseam_in.toFixed(1)}"` : `${p.outseam_cm.toFixed(1)}cm`}
                </div>
              </div>
            </div>
          )
        })}
      </div>
    )
  }

  const applyPreset = (y1: number, y2: number) => {
    const i1 = seasons.findIndex((s) => s.start_year === y1)
    const i2 = seasons.findIndex((s) => s.start_year === y2)
    if (i1 >= 0) onChangeLeft(i1)
    if (i2 >= 0) onChangeRight(i2)
  }

  return (
    <section className="rounded-lg border border-line/90 bg-paper p-5 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line pb-4">
        <div>
          <div className="flex items-center gap-2 text-brass text-xs font-mono-num uppercase tracking-widest">
            <Columns2 className="h-4 w-4" />
            Head-to-Head Era Comparison
          </div>
          <h2 className="mt-1 font-display text-2xl sm:text-3xl font-bold tracking-tight text-ink">
            Compare Any Two NBA Seasons Side-by-Side
          </h2>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => applyPreset(p.y1, p.y2)}
              className="rounded-lg border border-line/80 bg-surface px-2.5 py-1.5 text-[11px] font-medium text-ink transition hover:border-brass/60 hover:text-brass"
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-[1fr_auto_1fr] items-center">
        {/* Left Season Panel */}
        <div className="rounded-lg border border-line bg-surface p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <select
              value={leftIdx}
              onChange={(e) => onChangeLeft(Number(e.target.value))}
              className="max-w-full rounded-lg border border-line bg-paper px-3 py-1.5 font-mono-num text-sm font-semibold text-ink focus:border-brass focus:outline-none"
            >
              {seasons.map((s, idx) => (
                <option key={s.season} value={idx}>
                  {s.season} NBA ({s.mean_in.toFixed(1)}&quot; / {s.sock ? `${s.sock.mean_in.toFixed(1)}" sock` : '—'})
                </option>
              ))}
            </select>
            <div className="text-right font-mono-num">
              <div className="text-base font-bold text-brass">
                Shorts {unit === 'in' ? `${left.mean_in.toFixed(1)}"` : `${left.mean_cm.toFixed(1)} cm`}
              </div>
              {left.sock && (
                <div className="text-xs font-semibold text-ocean">
                  Socks {unit === 'in' ? `${left.sock.mean_in.toFixed(1)}"` : `${left.sock.mean_cm.toFixed(1)} cm`} ({left.sock.mean_pct_shin.toFixed(0)}% shin)
                </div>
              )}
            </div>
          </div>

          <div className="mt-4 grid grid-cols-1 sm:grid-cols-[185px_1fr] gap-4 items-center">
            <ShortsSilhouette
              season={left.season}
              startYear={left.start_year}
              outseamIn={left.mean_in}
              sockHeightIn={left.sock?.mean_in ?? null}
              sockStriped={(left.sock?.stripes_pct ?? 0) >= 30}
              unit={unit}
              shortestIn={shortestIn}
              longestIn={longestIn}
              eraColor={getEraColor(left.era_id)}
              playerLabel={`${left.season} Mean`}
              emphasize={studyMode}
              compact
            />
            {renderPreviewPanel(left)}
          </div>
        </div>

        {/* Center Dual Shift Callout */}
        <div className="flex flex-col items-center justify-center rounded-lg border border-line/80 bg-surface px-5 py-4 text-center space-y-2">
          <span className="font-mono-num text-[10.5px] uppercase tracking-widest text-muted">Era Shift</span>
          <div>
            <div className="font-mono-num text-[10px] uppercase text-brass/80">Shorts</div>
            <div className="font-mono-num text-2xl font-bold text-brass">{fmtSigned(deltaIn)}</div>
          </div>
          {left.sock && right.sock && (
            <div className="border-t border-line pt-2 w-full">
              <div className="font-mono-num text-[10px] uppercase text-ocean/80">Socks</div>
              <div className="font-mono-num text-xl font-bold text-ocean">{fmtSigned(sockDeltaIn)}</div>
            </div>
          )}
          <div className="pt-1 flex items-center gap-1 text-xs text-ink">
            <span>{left.start_year}</span>
            <ArrowRight className="h-3.5 w-3.5 text-brass" />
            <span>{right.start_year}</span>
          </div>
          <div className="text-[11px] text-muted">{Math.abs(right.start_year - left.start_year)} seasons apart</div>
        </div>

        {/* Right Season Panel */}
        <div className="rounded-lg border border-line bg-surface p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <select
              value={rightIdx}
              onChange={(e) => onChangeRight(Number(e.target.value))}
              className="max-w-full rounded-lg border border-line bg-paper px-3 py-1.5 font-mono-num text-sm font-semibold text-ink focus:border-brass focus:outline-none"
            >
              {seasons.map((s, idx) => (
                <option key={s.season} value={idx}>
                  {s.season} NBA ({s.mean_in.toFixed(1)}&quot; / {s.sock ? `${s.sock.mean_in.toFixed(1)}" sock` : '—'})
                </option>
              ))}
            </select>
            <div className="text-right font-mono-num">
              <div className="text-base font-bold text-brass">
                Shorts {unit === 'in' ? `${right.mean_in.toFixed(1)}"` : `${right.mean_cm.toFixed(1)} cm`}
              </div>
              {right.sock && (
                <div className="text-xs font-semibold text-ocean">
                  Socks {unit === 'in' ? `${right.sock.mean_in.toFixed(1)}"` : `${right.sock.mean_cm.toFixed(1)} cm`} ({right.sock.mean_pct_shin.toFixed(0)}% shin)
                </div>
              )}
            </div>
          </div>

          <div className="mt-4 grid grid-cols-1 sm:grid-cols-[185px_1fr] gap-4 items-center">
            <ShortsSilhouette
              season={right.season}
              startYear={right.start_year}
              outseamIn={right.mean_in}
              sockHeightIn={right.sock?.mean_in ?? null}
              sockStriped={(right.sock?.stripes_pct ?? 0) >= 30}
              unit={unit}
              shortestIn={shortestIn}
              longestIn={longestIn}
              eraColor={getEraColor(right.era_id)}
              playerLabel={`${right.season} Mean`}
              emphasize={studyMode}
              compact
            />
            {renderPreviewPanel(right)}
          </div>
        </div>
      </div>
    </section>
  )
}
