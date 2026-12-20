import React, { useState } from 'react'
import { BarChart3, Ruler } from 'lucide-react'
import type { HeightBracketStat, PositionAnalysisSummary, PositionCode } from '../types'

interface PositionAndHeightPanelProps {
  positionAnalysis: PositionAnalysisSummary
  heightAnalysis: HeightBracketStat[]
  unit: 'in' | 'cm'
  mode?: 'shorts' | 'socks'
}

const POS_COLORS: Record<PositionCode, string> = {
  PG: '#38bdf8',
  SG: '#34d399',
  SF: '#fbbf24',
  PF: '#fb923c',
  C: '#f43f5e',
}

const POS_NAMES: Record<PositionCode, string> = {
  PG: 'Point Guard',
  SG: 'Shooting Guard',
  SF: 'Small Forward',
  PF: 'Power Forward',
  C: 'Center',
}

export const PositionAndHeightPanel: React.FC<PositionAndHeightPanelProps> = ({
  positionAnalysis,
  heightAnalysis,
  unit,
  mode = 'shorts',
}) => {
  const [activePos, setActivePos] = useState<PositionCode | null>(null)
  const isSocks = mode === 'socks'
  const mult = unit === 'in' ? 1 : 2.54
  const fmt = (v: number) => (unit === 'in' ? `${v.toFixed(1)}"` : `${(v * 2.54).toFixed(1)} cm`)
  const fmtSigned = (v: number) => `${v >= 0 ? '+' : ''}${unit === 'in' ? `${v.toFixed(2)}"` : `${(v * 2.54).toFixed(1)}cm`}`

  const W = 680
  const H = 260
  const pad = { top: 18, right: 20, bottom: 32, left: 46 }
  const innerW = W - pad.left - pad.right
  const innerH = H - pad.top - pad.bottom

  const years = positionAnalysis.years
  const minY = years[0] ?? 1946
  const maxY = years[years.length - 1] ?? 2026
  const xS = (yr: number) => pad.left + ((yr - minY) / Math.max(1, maxY - minY)) * innerW
  const yMin = (isSocks ? 2.0 : 9.5) * mult
  const yMax = (isSocks ? 12.0 : 21.5) * mult
  const yS = (valIn: number) => {
    const v = Math.max(yMin, Math.min(yMax, valIn * mult))
    return pad.top + innerH - ((v - yMin) / (yMax - yMin)) * innerH
  }
  const yTicksIn = isSocks ? [3, 6, 9, 12] : [10, 13, 16, 19]
  const xTicks = [1946, 1960, 1975, 1990, 2005, 2020]

  const maxBracketOut = Math.max(...heightAnalysis.map((b) => b.avg_outseam_in), isSocks ? 7 : 20)

  return (
    <section className="rounded-2xl border border-slate-800/90 bg-[#131822] p-5 sm:p-6 space-y-5">
      <div className="border-b border-slate-800 pb-4">
        <div className={`flex items-center gap-2 text-xs font-mono-num uppercase tracking-widest ${isSocks ? 'text-cyan-400' : 'text-emerald-400'}`}>
          <BarChart3 className="h-4 w-4" />
          Full-League Positional &amp; Anthropometric Breakdown ({isSocks ? 'Sock Height' : 'Shorts Length'})
        </div>
        <h2 className="mt-1 font-display text-2xl sm:text-3xl font-bold tracking-wide text-white">
          {isSocks
            ? 'Sock Height by Position & Player Height Across 81 Seasons'
            : 'Shorts Length by Position & Player Height Across 81 Seasons'}
        </h2>
        <p className="mt-1 max-w-3xl text-xs sm:text-sm text-slate-400">
          {isSocks ? (
            <>
              Joined to Basketball-Reference positions and official heights, every position (<span className="text-slate-200">PG → C</span>)
              rode the exact same 1970s tube-sock peak and 1990s–2000s ankle-sock drop, while taller players wear slightly taller socks above the ankle.
            </>
          ) : (
            <>
              With full-roster coverage joined to Basketball-Reference positions and official heights, we can separate
              stylistic shifts by position (<span className="text-slate-200">PG → C</span>) from pure anatomical height scaling.
            </>
          )}
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.35fr_1fr]">
        {/* Left: Multi-line Position Trends */}
        <div className="rounded-xl border border-slate-800 bg-[#0f141d] p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-display text-lg font-bold tracking-wide text-white">
              {isSocks ? 'Smoothed Sock Height by Position (1946–2027)' : 'Smoothed Outseam by Position (1946–2027)'}
            </h3>
            <div className="flex flex-wrap gap-1.5">
              {positionAnalysis.positions.map((p) => {
                const isSel = activePos === p.pos
                return (
                  <button
                    key={p.pos}
                    type="button"
                    onMouseEnter={() => setActivePos(p.pos)}
                    onMouseLeave={() => setActivePos(null)}
                    onClick={() => setActivePos((prev) => (prev === p.pos ? null : p.pos))}
                    className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 font-mono-num text-[11px] transition ${
                      isSel
                        ? 'border-white/50 bg-slate-800 text-white'
                        : 'border-slate-800 bg-[#141a26] text-slate-300 hover:border-slate-600'
                    }`}
                  >
                    <span className="h-2 w-2 rounded-full" style={{ backgroundColor: POS_COLORS[p.pos] }} />
                    {p.pos}
                  </button>
                )
              })}
            </div>
          </div>

          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
            {yTicksIn.map((tv) => {
              const y = yS(tv)
              return (
                <g key={tv}>
                  <line x1={pad.left} y1={y} x2={W - pad.right} y2={y} stroke="#1f2736" strokeWidth="1" />
                  <text x={pad.left - 8} y={y + 3.5} textAnchor="end" className="fill-slate-400 text-[10px] font-mono-num">
                    {fmt(tv)}
                  </text>
                </g>
              )
            })}
            {xTicks.map((yr) => {
              const x = xS(yr)
              return (
                <g key={yr}>
                  <line x1={x} y1={pad.top + innerH} x2={x} y2={pad.top + innerH + 5} stroke="#475569" strokeWidth="1" />
                  <text x={x} y={pad.top + innerH + 18} textAnchor="middle" className="fill-slate-400 text-[10px] font-mono-num">
                    {yr}
                  </text>
                </g>
              )
            })}
            <line x1={pad.left} y1={pad.top + innerH} x2={W - pad.right} y2={pad.top + innerH} stroke="#334155" strokeWidth="1" />

            {positionAnalysis.positions.map((ps) => {
              const d = ps.trend_in
                .map((v, i) => `${i === 0 ? 'M' : 'L'} ${xS(years[i]).toFixed(1)},${yS(v).toFixed(1)}`)
                .join(' ')
              const dimmed = activePos !== null && activePos !== ps.pos
              return (
                <path
                  key={ps.pos}
                  d={d}
                  fill="none"
                  stroke={POS_COLORS[ps.pos]}
                  strokeWidth={activePos === ps.pos ? 3.2 : 2}
                  strokeOpacity={dimmed ? 0.18 : 0.9}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              )
            })}
          </svg>

          <div className="grid grid-cols-5 gap-2 pt-1 font-mono-num text-center">
            {positionAnalysis.positions.map((p) => (
              <div
                key={p.pos}
                onMouseEnter={() => setActivePos(p.pos)}
                onMouseLeave={() => setActivePos(null)}
                className="rounded-lg border border-slate-800/80 bg-[#141a26] p-2 cursor-default"
              >
                <div className="text-[11px] font-bold" style={{ color: POS_COLORS[p.pos] }}>
                  {p.pos}
                </div>
                <div className="text-[10px] text-slate-400 truncate">{POS_NAMES[p.pos].split(' ')[0]}</div>
                <div className="mt-1 text-xs font-bold text-white">{fmtSigned(p.era_adjusted_diff_in)}</div>
                <div className="text-[9.5px] text-slate-500">vs era · n={p.count.toLocaleString()}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Right: Height Bracket Scaling */}
        <div className="rounded-xl border border-slate-800 bg-[#0f141d] p-4 flex flex-col justify-between space-y-3">
          <div>
            <div className={`flex items-center gap-1.5 text-[11px] font-mono-num uppercase tracking-wider ${isSocks ? 'text-cyan-300' : 'text-amber-300'}`}>
              <Ruler className="h-3.5 w-3.5" />
              {isSocks ? 'Height vs. Sock Height Scaling' : 'Height vs. Shorts Scaling'}
            </div>
            <h3 className="mt-0.5 font-display text-lg font-bold tracking-wide text-white">
              {isSocks
                ? 'Big Men Wear Slightly Taller Socks, Consistent % of Shin'
                : 'Taller Players Wear Longer Outseams, Similar % of Height'}
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              {isSocks
                ? 'Era-detrended sock height above the ankle across player height brackets, paired with percentage of anatomical shin covered.'
                : 'Era-detrended comparison across height brackets isolates how much of raw outseam variance comes purely from leg length.'}
            </p>
          </div>

          <div className="space-y-2.5">
            {heightAnalysis.map((b) => {
              const barPct = Math.min(100, Math.max(12, (b.avg_outseam_in / maxBracketOut) * 100))
              return (
                <div key={b.id} className="rounded-lg border border-slate-800/80 bg-[#141a26] p-2.5">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-mono-num font-bold text-white">{b.label}</span>
                    <span className="font-mono-num text-[11px] text-slate-400">
                      n={b.count.toLocaleString()} ·{' '}
                      <span className="text-sky-300">
                        {b.avg_pct_height.toFixed(1)}% {isSocks ? 'shin' : 'H'}
                      </span>
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-center gap-2.5">
                    <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-slate-800/90">
                      <div
                        className={`h-full rounded-full bg-gradient-to-r ${
                          isSocks ? 'from-cyan-500/80 to-cyan-300' : 'from-amber-500/80 to-amber-300'
                        }`}
                        style={{ width: `${barPct}%` }}
                      />
                    </div>
                    <div className="w-28 text-right font-mono-num text-[11px]">
                      <span className={`font-bold ${isSocks ? 'text-cyan-300' : 'text-amber-300'}`}>{fmt(b.avg_outseam_in)}</span>{' '}
                      <span className={b.era_adjusted_diff_in >= 0 ? 'text-emerald-300' : 'text-rose-300'}>
                        ({fmtSigned(b.era_adjusted_diff_in)})
                      </span>
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      </div>
    </section>
  )
}
