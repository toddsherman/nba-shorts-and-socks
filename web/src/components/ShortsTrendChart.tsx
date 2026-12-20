import React, { useEffect, useMemo, useRef, useState } from 'react'
import type { HistoricalEra, Milestone, SeasonSummary, StudyMode } from '../types'

export type ChartMetric = 'outseam' | 'pct_height' | 'hem_to_knee'
export type SockChartMetric = 'sock_height' | 'pct_shin' | 'above_shoe'
export type PoseFilter = 'all' | 'standing_upright' | 'walking_jogging' | 'dribbling_crouching' | 'jumping_shooting'
export type ColorMode = 'standard' | 'pose' | 'position'

interface ShortsTrendChartProps {
  seasons: SeasonSummary[]
  eras: HistoricalEra[]
  milestones: Milestone[]
  selectedIndex: number
  onSelectIndex: (index: number) => void
  unit: 'in' | 'cm'
  studyMode: StudyMode
  metric: ChartMetric
  sockMetric: SockChartMetric
  showPlayers: boolean
  showBands: boolean
  colorMode: ColorMode
  showRaw2D: boolean
  poseFilter: PoseFilter
  posFilter: string
  correlationR?: number
}

const POSE_CODE_TO_STR = ['standing_upright', 'walking_jogging', 'dribbling_crouching', 'jumping_shooting'] as const
const POSE_COLORS = ['#38bdf8', '#34d399', '#f59e0b', '#a78bfa']
const POS_CODE_TO_STR = ['PG', 'SG', 'SF', 'PF', 'C'] as const
const POS_COLORS = ['#38bdf8', '#34d399', '#fbbf24', '#fb923c', '#f43f5e']

function hashJitter(seed: number): number {
  let x = (seed ^ 0x9e3779b9) >>> 0
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0
  x = (x ^ (x >>> 16)) >>> 0
  return ((x % 1000) / 1000 - 0.5) * 0.62
}

export const ShortsTrendChart: React.FC<ShortsTrendChartProps> = ({
  seasons,
  eras,
  milestones,
  selectedIndex,
  onSelectIndex,
  unit,
  studyMode,
  metric,
  sockMetric,
  showPlayers,
  showBands,
  colorMode,
  showRaw2D,
  poseFilter,
  posFilter,
  correlationR,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null)
  const [isDragging, setIsDragging] = useState(false)

  const W = 1120
  const H = 450
  const pad = { top: 42, right: studyMode === 'both' ? 66 : 32, bottom: 60, left: 64 }
  const innerW = W - pad.left - pad.right
  const innerH = H - pad.top - pad.bottom

  const minYear = seasons[0]?.start_year ?? 1946
  const maxYear = seasons[seasons.length - 1]?.start_year ?? 2026
  const xScale = (year: number) => pad.left + ((year - minYear) / Math.max(1, maxYear - minYear)) * innerW
  const mult = unit === 'in' ? 1 : 2.54

  // Primary Y-axis scaling (Shorts in 'shorts'/'both'; Socks in 'socks')
  const { yMin, yMax, yTicks, formatVal, getSeasonVal, getSeasonTrend } = useMemo(() => {
    if (studyMode === 'socks') {
      if (sockMetric === 'pct_shin') {
        return {
          yMin: 0,
          yMax: 92,
          yTicks: [0, 20, 40, 60, 80],
          formatVal: (v: number) => `${v.toFixed(0)}%`,
          getSeasonVal: (s: SeasonSummary) => s.sock?.mean_pct_shin ?? 0,
          getSeasonTrend: (s: SeasonSummary) => s.sock?.trend_pct_shin ?? 0,
        }
      }
      if (sockMetric === 'above_shoe') {
        return {
          yMin: 0,
          yMax: 16 * mult,
          yTicks: unit === 'in' ? [0, 4, 8, 12, 16] : [0, 10, 20, 30, 40],
          formatVal: (v: number) => (unit === 'in' ? `${v.toFixed(1)}"` : `${v.toFixed(0)} cm`),
          getSeasonVal: (s: SeasonSummary) => (s.sock?.mean_above_shoe_in ?? 0) * mult,
          getSeasonTrend: (s: SeasonSummary) => (s.sock?.trend_above_shoe_in ?? 0) * mult,
        }
      }
      return {
        yMin: 0,
        yMax: 17 * mult,
        yTicks: unit === 'in' ? [0, 4, 8, 12, 16] : [0, 10, 20, 30, 40],
        formatVal: (v: number) => (unit === 'in' ? `${v.toFixed(1)}"` : `${v.toFixed(0)} cm`),
        getSeasonVal: (s: SeasonSummary) => (unit === 'in' ? s.sock?.mean_in ?? 0 : s.sock?.mean_cm ?? 0),
        getSeasonTrend: (s: SeasonSummary) => (unit === 'in' ? s.sock?.trend_in ?? 0 : s.sock?.trend_cm ?? 0),
      }
    }

    // Shorts or Both (left axis = Shorts)
    if (studyMode === 'shorts' && metric === 'pct_height') {
      return {
        yMin: 11,
        yMax: 32,
        yTicks: [12, 16, 20, 24, 28, 32],
        formatVal: (v: number) => `${v.toFixed(1)}%`,
        getSeasonVal: (s: SeasonSummary) => s.mean_pct_height,
        getSeasonTrend: (s: SeasonSummary) => s.trend_pct_height,
      }
    }
    if (studyMode === 'shorts' && metric === 'hem_to_knee') {
      return {
        yMin: -14 * mult,
        yMax: 5 * mult,
        yTicks: unit === 'in' ? [-12, -8, -4, 0, 4] : [-30, -20, -10, 0, 10],
        formatVal: (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(1)}${unit === 'in' ? '"' : ' cm'}`,
        getSeasonVal: (s: SeasonSummary) => (s.mean_hem_to_knee_in ?? 0) * mult,
        getSeasonTrend: (s: SeasonSummary) => (s.trend_hem_to_knee_in ?? 0) * mult,
      }
    }
    return {
      yMin: (studyMode === 'both' ? 8.0 : 8.5) * mult,
      yMax: 24.5 * mult,
      yTicks: unit === 'in' ? [10, 14, 18, 22] : [25, 35, 45, 55],
      formatVal: (v: number) => (unit === 'in' ? `${v.toFixed(1)}"` : `${v.toFixed(1)} cm`),
      getSeasonVal: (s: SeasonSummary) => (unit === 'in' ? s.mean_in : s.mean_cm),
      getSeasonTrend: (s: SeasonSummary) => (unit === 'in' ? s.trend_in : s.trend_cm),
    }
  }, [studyMode, metric, sockMetric, unit, mult])

  const yScale = (val: number) => {
    const clamped = Math.max(yMin, Math.min(yMax, val))
    return pad.top + innerH - ((clamped - yMin) / (yMax - yMin)) * innerH
  }

  // Secondary Right Y-axis for Socks when in 'both' mode (0" to 17" — matches individual sock scatter range with zero clamping)
  const sockRMin = 0.0 * mult
  const sockRMax = 17.0 * mult
  const sockRTicks = unit === 'in' ? [0, 4, 8, 12, 16] : [0, 10, 20, 30, 40]
  const yScaleSockRight = (valIn: number) => {
    const v = valIn * mult
    const clamped = Math.max(sockRMin, Math.min(sockRMax, v))
    return pad.top + innerH - ((clamped - sockRMin) / (sockRMax - sockRMin)) * innerH
  }

  const totalVisibleDots = useMemo(() => {
    let cnt = 0
    for (const s of seasons) {
      if (studyMode === 'both') {
        if (s.dots) {
          for (const d of s.dots) {
            if (poseFilter !== 'all' && POSE_CODE_TO_STR[d[3]] !== poseFilter) continue
            if (posFilter !== 'all' && (d[4] < 0 || POS_CODE_TO_STR[d[4]] !== posFilter)) continue
            cnt++
          }
        }
        if (s.sock_dots) {
          for (const d of s.sock_dots) {
            if (poseFilter !== 'all' && POSE_CODE_TO_STR[d[3]] !== poseFilter) continue
            if (posFilter !== 'all' && (d[4] < 0 || POS_CODE_TO_STR[d[4]] !== posFilter)) continue
            cnt++
          }
        }
        continue
      }
      const arr = studyMode === 'socks' ? s.sock_dots : s.dots
      if (!arr) continue
      for (const d of arr) {
        if (studyMode === 'shorts' && metric === 'hem_to_knee' && d[2] === null) continue
        if (studyMode === 'socks' && sockMetric === 'above_shoe' && d[2] === null) continue
        if (poseFilter !== 'all' && POSE_CODE_TO_STR[d[3]] !== poseFilter) continue
        if (posFilter !== 'all' && (d[4] < 0 || POS_CODE_TO_STR[d[4]] !== posFilter)) continue
        cnt++
      }
    }
    return cnt
  }, [seasons, studyMode, metric, sockMetric, poseFilter, posFilter])

  // 60 FPS HiDPI <canvas> scatter cloud
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    canvas.width = W * dpr
    canvas.height = H * dpr
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, W, H)

    if (!showPlayers) return

    if (studyMode === 'both') {
      const baseRadius = 1.65
      // Pass 1: all non-selected seasons (soft dual-color amber shorts + cyan socks clouds)
      // Pass 2: selected season on top (bright highlighted amber & cyan points)
      for (const pass of [0, 1]) {
        for (let sIdx = 0; sIdx < seasons.length; sIdx++) {
          const isSelected = sIdx === selectedIndex
          if ((pass === 0 && isSelected) || (pass === 1 && !isSelected)) continue
          const s = seasons[sIdx]
          const r = isSelected ? 3.0 : baseRadius

          // Individual Shorts observations (left axis, amber)
          if (s.dots && s.dots.length) {
            ctx.fillStyle = isSelected ? '#fbbf24' : '#f59e0b'
            ctx.globalAlpha = isSelected ? 0.90 : 0.24
            for (let i = 0; i < s.dots.length; i++) {
              const d = s.dots[i]
              if (poseFilter !== 'all' && POSE_CODE_TO_STR[d[3]] !== poseFilter) continue
              if (posFilter !== 'all' && (d[4] < 0 || POS_CODE_TO_STR[d[4]] !== posFilter)) continue
              const cx = xScale(s.start_year + hashJitter(sIdx * 10007 + i * 31))
              const cy = yScale(d[0] * mult)
              ctx.beginPath()
              ctx.arc(cx, cy, r, 0, Math.PI * 2)
              ctx.fill()
            }
          }

          // Individual Sock observations (right axis, cyan)
          if (s.sock_dots && s.sock_dots.length) {
            ctx.fillStyle = isSelected ? '#67e8f9' : '#22d3ee'
            ctx.globalAlpha = isSelected ? 0.90 : 0.26
            for (let i = 0; i < s.sock_dots.length; i++) {
              const d = s.sock_dots[i]
              if (poseFilter !== 'all' && POSE_CODE_TO_STR[d[3]] !== poseFilter) continue
              if (posFilter !== 'all' && (d[4] < 0 || POS_CODE_TO_STR[d[4]] !== posFilter)) continue
              const cx = xScale(s.start_year + hashJitter(sIdx * 10007 + i * 31 + 7919))
              const cy = yScaleSockRight(d[0])
              ctx.beginPath()
              ctx.arc(cx, cy, r, 0, Math.PI * 2)
              ctx.fill()
            }
          }
        }
      }
      ctx.globalAlpha = 1
      return
    }

    const denseFactor = totalVisibleDots > 4000 ? 0.68 : totalVisibleDots > 2000 ? 0.84 : 1.0
    const baseRadius = totalVisibleDots > 5000 ? 1.55 : 2.1

    for (let sIdx = 0; sIdx < seasons.length; sIdx++) {
      const s = seasons[sIdx]
      const isSelected = sIdx === selectedIndex
      const dots = studyMode === 'socks' ? s.sock_dots : s.dots
      if (!dots || !dots.length) continue

      for (let i = 0; i < dots.length; i++) {
        const d = dots[i]
        if (studyMode === 'shorts' && metric === 'hem_to_knee' && d[2] === null) continue
        if (studyMode === 'socks' && sockMetric === 'above_shoe' && d[2] === null) continue
        if (poseFilter !== 'all' && POSE_CODE_TO_STR[d[3]] !== poseFilter) continue
        if (posFilter !== 'all' && (d[4] < 0 || POS_CODE_TO_STR[d[4]] !== posFilter)) continue

        let rawVal = 0
        if (studyMode === 'socks') {
          rawVal = sockMetric === 'pct_shin' ? d[1] : sockMetric === 'above_shoe' ? (d[2] ?? 0) * mult : d[0] * mult
        } else {
          rawVal = metric === 'pct_height' ? d[1] : metric === 'hem_to_knee' ? (d[2] ?? 0) * mult : d[0] * mult
        }
        const cx = xScale(s.start_year + hashJitter(sIdx * 10007 + i * 31))
        const cy = yScale(rawVal)

        let color = isSelected ? (studyMode === 'socks' ? '#22d3ee' : '#fbbf24') : '#94a3b8'
        if (colorMode === 'pose') {
          color = POSE_COLORS[d[3]] ?? '#94a3b8'
        } else if (colorMode === 'position') {
          color = d[4] >= 0 ? POS_COLORS[d[4]] : '#64748b'
        }

        ctx.globalAlpha = isSelected ? 0.92 : (colorMode === 'standard' ? 0.30 : 0.46) * denseFactor
        ctx.fillStyle = color
        ctx.beginPath()
        ctx.arc(cx, cy, isSelected ? 3.2 : baseRadius, 0, Math.PI * 2)
        ctx.fill()
      }
    }
    ctx.globalAlpha = 1
  }, [seasons, selectedIndex, showPlayers, studyMode, unit, metric, sockMetric, colorMode, poseFilter, posFilter, totalVisibleDots, yMin, yMax, mult])

  const {
    meanPath,
    trendPath,
    raw2dTrendPath,
    iqrBandPath,
    ci95BandPath,
    dualSockTrendPath,
    dualSockCiPath,
    maxSeasonN,
  } = useMemo(() => {
    const valid = seasons.filter((s) => (studyMode === 'socks' ? (s.sock?.n_obs ?? 0) > 0 : s.n_players > 0))
    if (!valid.length) {
      return {
        meanPath: '',
        trendPath: '',
        raw2dTrendPath: '',
        iqrBandPath: '',
        ci95BandPath: '',
        dualSockTrendPath: '',
        dualSockCiPath: '',
        maxSeasonN: 20,
      }
    }
    const mPts = valid.map((s) => `${xScale(s.start_year).toFixed(1)},${yScale(getSeasonVal(s)).toFixed(1)}`)
    const tPts = valid.map((s) => `${xScale(s.start_year).toFixed(1)},${yScale(getSeasonTrend(s)).toFixed(1)}`)

    let rawPts: string[] = []
    if (studyMode === 'shorts' && metric === 'outseam') {
      rawPts = valid.map((s) => `${xScale(s.start_year).toFixed(1)},${yScale(s.trend_2d_raw_in * mult).toFixed(1)}`)
    } else if (studyMode === 'socks' && sockMetric === 'sock_height') {
      rawPts = valid.map((s) => `${xScale(s.start_year).toFixed(1)},${yScale((s.sock?.trend_2d_raw_in ?? 0) * mult).toFixed(1)}`)
    }

    let iqr = ''
    let ci95 = ''
    if (studyMode === 'shorts' && metric === 'outseam') {
      const q75 = valid.map((s) => `${xScale(s.start_year).toFixed(1)},${yScale(s.q75_in * mult).toFixed(1)}`)
      const q25 = [...valid].reverse().map((s) => `${xScale(s.start_year).toFixed(1)},${yScale(s.q25_in * mult).toFixed(1)}`)
      iqr = `M ${q75.join(' L ')} L ${q25.join(' L ')} Z`
      const cHi = valid.map((s) => `${xScale(s.start_year).toFixed(1)},${yScale(s.ci95_high_in * mult).toFixed(1)}`)
      const cLo = [...valid].reverse().map((s) => `${xScale(s.start_year).toFixed(1)},${yScale(s.ci95_low_in * mult).toFixed(1)}`)
      ci95 = `M ${cHi.join(' L ')} L ${cLo.join(' L ')} Z`
    } else if (studyMode === 'socks' && sockMetric === 'sock_height') {
      const q75 = valid.map((s) => `${xScale(s.start_year).toFixed(1)},${yScale((s.sock?.q75_in ?? 0) * mult).toFixed(1)}`)
      const q25 = [...valid].reverse().map((s) => `${xScale(s.start_year).toFixed(1)},${yScale((s.sock?.q25_in ?? 0) * mult).toFixed(1)}`)
      iqr = `M ${q75.join(' L ')} L ${q25.join(' L ')} Z`
      const cHi = valid.map((s) => `${xScale(s.start_year).toFixed(1)},${yScale((s.sock?.ci95_high_in ?? 0) * mult).toFixed(1)}`)
      const cLo = [...valid].reverse().map((s) => `${xScale(s.start_year).toFixed(1)},${yScale((s.sock?.ci95_low_in ?? 0) * mult).toFixed(1)}`)
      ci95 = `M ${cHi.join(' L ')} L ${cLo.join(' L ')} Z`
    } else if (studyMode === 'both') {
      const cHi = valid.map((s) => `${xScale(s.start_year).toFixed(1)},${yScale(s.ci95_high_in * mult).toFixed(1)}`)
      const cLo = [...valid].reverse().map((s) => `${xScale(s.start_year).toFixed(1)},${yScale(s.ci95_low_in * mult).toFixed(1)}`)
      ci95 = `M ${cHi.join(' L ')} L ${cLo.join(' L ')} Z`
    }

    let dSockPath = ''
    let dSockCi = ''
    if (studyMode === 'both') {
      const sv = seasons.filter((s) => (s.sock?.n_obs ?? 0) > 0)
      if (sv.length) {
        dSockPath = `M ${sv.map((s) => `${xScale(s.start_year).toFixed(1)},${yScaleSockRight(s.sock!.trend_in).toFixed(1)}`).join(' L ')}`
        const sHi = sv.map((s) => `${xScale(s.start_year).toFixed(1)},${yScaleSockRight(s.sock!.ci95_high_in).toFixed(1)}`)
        const sLo = [...sv].reverse().map((s) => `${xScale(s.start_year).toFixed(1)},${yScaleSockRight(s.sock!.ci95_low_in).toFixed(1)}`)
        dSockCi = `M ${sHi.join(' L ')} L ${sLo.join(' L ')} Z`
      }
    }

    return {
      meanPath: `M ${mPts.join(' L ')}`,
      trendPath: `M ${tPts.join(' L ')}`,
      raw2dTrendPath: rawPts.length ? `M ${rawPts.join(' L ')}` : '',
      iqrBandPath: iqr,
      ci95BandPath: ci95,
      dualSockTrendPath: dSockPath,
      dualSockCiPath: dSockCi,
      maxSeasonN: Math.max(...valid.map((s) => (studyMode === 'socks' ? s.sock?.n_obs ?? 0 : s.n_players)), 20),
    }
  }, [seasons, studyMode, metric, sockMetric, unit, yMin, yMax, mult])

  const handlePointerToIndex = (clientX: number) => {
    const svg = svgRef.current
    if (!svg) return
    const rect = svg.getBoundingClientRect()
    const svgX = ((clientX - rect.left) / rect.width) * W
    const frac = Math.max(0, Math.min(1, (svgX - pad.left) / innerW))
    const idx = Math.round(frac * (seasons.length - 1))
    onSelectIndex(idx)
    setHoveredIdx(idx)
  }

  const activeIdx = hoveredIdx ?? selectedIndex
  const activeSeason = seasons[activeIdx] ?? seasons[0]
  const selectedSeason = seasons[selectedIndex] ?? seasons[0]
  const yearTicks = [1946, 1955, 1965, 1975, 1985, 1995, 2005, 2015, 2026]
  const accentHex = studyMode === 'socks' ? '#22d3ee' : '#f59e0b'

  return (
    <div className="relative select-none">
      <canvas
        ref={canvasRef}
        className="pointer-events-none absolute inset-0 h-full w-full"
        style={{ aspectRatio: `${W} / ${H}` }}
      />

      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="relative z-10 w-full h-auto cursor-crosshair overflow-visible"
        onMouseDown={(e) => {
          setIsDragging(true)
          handlePointerToIndex(e.clientX)
        }}
        onMouseMove={(e) => {
          if (isDragging) {
            handlePointerToIndex(e.clientX)
          } else {
            const rect = svgRef.current?.getBoundingClientRect()
            if (!rect) return
            const svgX = ((e.clientX - rect.left) / rect.width) * W
            if (svgX >= pad.left - 8 && svgX <= W - pad.right + 8) {
              const frac = Math.max(0, Math.min(1, (svgX - pad.left) / innerW))
              setHoveredIdx(Math.round(frac * (seasons.length - 1)))
            }
          }
        }}
        onMouseUp={() => setIsDragging(false)}
        onMouseLeave={() => {
          setIsDragging(false)
          setHoveredIdx(null)
        }}
      >
        <defs>
          <linearGradient id="trendLineGrad" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#60a5fa" />
            <stop offset="48%" stopColor="#f59e0b" />
            <stop offset="72%" stopColor="#f43f5e" />
            <stop offset="100%" stopColor="#34d399" />
          </linearGradient>
          <linearGradient id="sockTrendGrad" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#60a5fa" />
            <stop offset="38%" stopColor="#22d3ee" />
            <stop offset="68%" stopColor="#f59e0b" />
            <stop offset="100%" stopColor="#a78bfa" />
          </linearGradient>
        </defs>

        {/* Historical Era Bands (neutral white alternating shading so data series colors stay pure) */}
        {eras.map((era, eraIdx) => {
          const x1 = xScale(Math.max(minYear, era.start_year))
          const x2 = xScale(Math.min(maxYear, era.end_year))
          return (
            <g key={era.id}>
              <rect
                x={x1}
                y={pad.top}
                width={Math.max(0, x2 - x1)}
                height={innerH}
                fill="#ffffff"
                fillOpacity={eraIdx % 2 === 0 ? 0.032 : 0.006}
              />
              {eraIdx > 0 && (
                <line
                  x1={x1}
                  y1={pad.top}
                  x2={x1}
                  y2={pad.top + innerH}
                  stroke="#ffffff"
                  strokeOpacity={0.08}
                  strokeWidth="1"
                />
              )}
              <text
                x={(x1 + x2) / 2}
                y={pad.top - 12}
                textAnchor="middle"
                className="fill-slate-400 text-[10.5px] font-display uppercase tracking-widest font-semibold"
              >
                {era.short_name}
              </text>
            </g>
          )
        })}

        {/* Left Horizontal Y Grid Lines */}
        {yTicks.map((tv) => {
          const y = yScale(tv)
          const isZero = studyMode === 'shorts' && metric === 'hem_to_knee' && tv === 0
          return (
            <g key={tv}>
              <line
                x1={pad.left}
                y1={y}
                x2={W - pad.right}
                y2={y}
                stroke={isZero ? '#f59e0b' : '#252c3b'}
                strokeWidth={isZero ? 1.4 : 1}
                strokeDasharray={isZero ? '5 4' : undefined}
                opacity={isZero ? 0.7 : 1}
              />
              <text
                x={pad.left - 10}
                y={y + 4}
                textAnchor="end"
                className={`${studyMode === 'both' ? 'fill-amber-300/90' : 'fill-slate-400'} text-[11px] font-mono-num`}
              >
                {formatVal(tv)}
              </text>
              {isZero && (
                <text x={W - pad.right - 4} y={y - 6} textAnchor="end" className="fill-amber-400/80 text-[10px] font-mono-num">
                  KNEE LINE (0&quot;)
                </text>
              )}
            </g>
          )
        })}

        {/* Right Y Axis Labels for Socks when in Dual-Axis 'both' Mode */}
        {studyMode === 'both' &&
          sockRTicks.map((tv) => {
            const y = yScaleSockRight(unit === 'in' ? tv : tv / 2.54)
            return (
              <g key={`rt-${tv}`}>
                <line x1={W - pad.right} y1={y} x2={W - pad.right + 5} y2={y} stroke="#22d3ee" strokeWidth="1" opacity="0.6" />
                <text x={W - pad.right + 10} y={y + 4} textAnchor="start" className="fill-cyan-300/90 text-[11px] font-mono-num">
                  {unit === 'in' ? `${tv.toFixed(0)}"` : `${tv.toFixed(0)}cm`}
                </text>
              </g>
            )
          })}

        {studyMode === 'both' && (
          <>
            <text x={pad.left - 8} y={pad.top - 12} textAnchor="end" className="fill-amber-300 text-[9.5px] font-mono-num uppercase">
              SHORTS
            </text>
            <text x={W - pad.right + 8} y={pad.top - 12} textAnchor="start" className="fill-cyan-300 text-[9.5px] font-mono-num uppercase">
              SOCKS
            </text>
          </>
        )}

        {/* Sample Density Histogram Mini-Bars along bottom baseline */}
        {seasons.map((s, idx) => {
          const x = xScale(s.start_year)
          const nVal = studyMode === 'socks' ? (s.sock?.n_obs ?? 0) : s.n_players
          const bh = Math.max(2, (nVal / maxSeasonN) * 26)
          const isSel = idx === selectedIndex
          return (
            <rect
              key={s.season}
              x={x - 3.5}
              y={pad.top + innerH - bh}
              width={7}
              height={bh}
              rx={1}
              fill={isSel ? '#e2e8f0' : studyMode === 'socks' ? '#22d3ee' : '#38bdf8'}
              fillOpacity={isSel ? 0.55 : 0.14}
            />
          )
        })}

        {/* X Axis Years */}
        {yearTicks.map((yr) => {
          const x = xScale(yr)
          return (
            <g key={yr}>
              <line x1={x} y1={pad.top + innerH} x2={x} y2={pad.top + innerH + 6} stroke="#475569" strokeWidth="1" />
              <text x={x} y={pad.top + innerH + 22} textAnchor="middle" className="fill-slate-400 text-[11.5px] font-mono-num">
                {yr}
              </text>
            </g>
          )
        })}
        <line x1={pad.left} y1={pad.top + innerH} x2={W - pad.right} y2={pad.top + innerH} stroke="#334155" strokeWidth="1.2" />

        {/* Statistical Distribution Ribbons */}
        {showBands && iqrBandPath && (
          <path d={iqrBandPath} fill={studyMode === 'socks' ? '#22d3ee' : '#f59e0b'} fillOpacity={0.11} />
        )}
        {showBands && ci95BandPath && (
          <path d={ci95BandPath} fill={studyMode === 'socks' ? '#38bdf8' : '#fbbf24'} fillOpacity={studyMode === 'both' ? 0.16 : 0.22} />
        )}
        {studyMode === 'both' && showBands && dualSockCiPath && (
          <path d={dualSockCiPath} fill="#22d3ee" fillOpacity={0.16} />
        )}

        {/* Milestone Reference Verticals */}
        {milestones.map((ms) => {
          const x = xScale(ms.year)
          return (
            <g key={`${ms.year}-${ms.label}`} opacity="0.6">
              <line x1={x} y1={pad.top + 6} x2={x} y2={pad.top + innerH} stroke="#64748b" strokeWidth="1" strokeDasharray="2 4" />
              <text
                x={x + 4}
                y={pad.top + innerH - 30}
                className="fill-slate-400 text-[9.5px] font-medium"
                transform={`rotate(-90 ${x + 4} ${pad.top + innerH - 30})`}
              >
                {ms.label}
              </text>
            </g>
          )
        })}

        {/* Optional Raw Uncorrected 2D Trend Overlay */}
        {showRaw2D && studyMode !== 'both' && raw2dTrendPath && (
          <path
            d={raw2dTrendPath}
            fill="none"
            stroke="#94a3b8"
            strokeWidth="2"
            strokeDasharray="6 4"
            strokeOpacity="0.82"
          />
        )}

        {/* Raw Annual Mean Line */}
        {meanPath && studyMode !== 'both' && (
          <path d={meanPath} fill="none" stroke="#e2e8f0" strokeWidth="1.2" strokeOpacity="0.45" strokeLinejoin="round" />
        )}

        {/* Primary Smoothed Historical Trend Line */}
        {trendPath && (
          <path
            d={trendPath}
            fill="none"
            stroke={studyMode === 'socks' ? 'url(#sockTrendGrad)' : studyMode === 'both' ? '#f59e0b' : 'url(#trendLineGrad)'}
            strokeWidth="3.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}

        {/* Secondary Sock Trend Line in 'both' Mirror Mode */}
        {studyMode === 'both' && dualSockTrendPath && (
          <path
            d={dualSockTrendPath}
            fill="none"
            stroke="#22d3ee"
            strokeWidth="3.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}

        {/* On-Chart Correlation Pill in 'both' Mode */}
        {studyMode === 'both' && correlationR !== undefined && (
          <g transform={`translate(${pad.left + 16}, ${pad.top + 14})`}>
            <rect x="0" y="0" width="295" height="30" rx="8" fill="#0d141f" fillOpacity="0.92" stroke="#334155" strokeWidth="1" />
            <text x="12" y="19" className="fill-slate-200 font-mono-num text-[11px] font-semibold">
              1965–2026 Inverse Correlation: <tspan fill="#22d3ee">r = {correlationR.toFixed(2)}</tspan>
            </text>
          </g>
        )}

        {/* Selected Season Persistent Vertical Playhead (neutral white so amber/cyan stay exclusively for Shorts/Socks) */}
        {selectedSeason && (
          <g>
            <line
              x1={xScale(selectedSeason.start_year)}
              y1={pad.top}
              x2={xScale(selectedSeason.start_year)}
              y2={pad.top + innerH}
              stroke="#f8fafc"
              strokeOpacity="0.88"
              strokeWidth="1.8"
            />
            <circle
              cx={xScale(selectedSeason.start_year)}
              cy={yScale(getSeasonTrend(selectedSeason))}
              r="6.5"
              fill={accentHex}
              stroke="#0e1116"
              strokeWidth="2.5"
            />
            {studyMode === 'both' && selectedSeason.sock && (
              <circle
                cx={xScale(selectedSeason.start_year)}
                cy={yScaleSockRight(selectedSeason.sock.trend_in)}
                r="6.5"
                fill="#22d3ee"
                stroke="#0e1116"
                strokeWidth="2.5"
              />
            )}
            <rect
              x={Math.min(W - pad.right - 68, Math.max(pad.left, xScale(selectedSeason.start_year) - 34))}
              y={pad.top + innerH + 28}
              width="68"
              height="20"
              rx="4"
              fill="#f1f5f9"
            />
            <text
              x={Math.min(W - pad.right - 34, Math.max(pad.left + 34, xScale(selectedSeason.start_year)))}
              y={pad.top + innerH + 41.5}
              textAnchor="middle"
              className="fill-[#0e1116] text-[11px] font-mono-num font-bold"
            >
              {selectedSeason.season}
            </text>
          </g>
        )}

        {/* Hover Cursor */}
        {hoveredIdx !== null && hoveredIdx !== selectedIndex && activeSeason && (
          <g pointerEvents="none">
            <line
              x1={xScale(activeSeason.start_year)}
              y1={pad.top}
              x2={xScale(activeSeason.start_year)}
              y2={pad.top + innerH}
              stroke="#e2e8f0"
              strokeWidth="1"
              strokeDasharray="3 3"
              opacity="0.55"
            />
            <circle
              cx={xScale(activeSeason.start_year)}
              cy={yScale(studyMode === 'both' ? getSeasonTrend(activeSeason) : getSeasonVal(activeSeason))}
              r="4.5"
              fill="#e2e8f0"
              stroke="#0e1116"
              strokeWidth="1.5"
            />
            {studyMode === 'both' && activeSeason.sock && (
              <circle
                cx={xScale(activeSeason.start_year)}
                cy={yScaleSockRight(activeSeason.sock.trend_in)}
                r="4.5"
                fill="#22d3ee"
                stroke="#0e1116"
                strokeWidth="1.5"
              />
            )}
          </g>
        )}
      </svg>

      {/* Smart Floating Tooltip */}
      {hoveredIdx !== null && activeSeason && (
        <div
          className="pointer-events-none absolute top-2 z-20 rounded-lg border border-slate-700/80 bg-[#151a24]/95 px-3.5 py-2.5 text-xs shadow-2xl backdrop-blur-md"
          style={{
            left: activeSeason.start_year > 1992 ? '72px' : undefined,
            right: activeSeason.start_year <= 1992 ? (studyMode === 'both' ? '74px' : '36px') : undefined,
          }}
        >
          <div className="space-y-1">
            <div className="flex items-center justify-between gap-4">
              <span className="font-display text-sm font-bold tracking-wide text-white">{activeSeason.season} NBA</span>
              <span className="font-mono-num text-[11px] text-sky-300">
                {studyMode === 'socks'
                  ? `${activeSeason.sock?.n_obs ?? 0} sock photos`
                  : `${activeSeason.n_unique_players}${activeSeason.roster_total_players ? `/${activeSeason.roster_total_players} (${activeSeason.coverage_pct}%)` : ' players'}`}
              </span>
            </div>

            {studyMode === 'both' ? (
              <div className="space-y-0.5 font-mono-num">
                <div className="flex items-center justify-between gap-4">
                  <span className="text-amber-300 font-semibold">
                    Shorts: {unit === 'in' ? `${activeSeason.trend_in.toFixed(1)}"` : `${activeSeason.trend_cm.toFixed(1)} cm`}
                  </span>
                  <span className="text-slate-400">mean {unit === 'in' ? `${activeSeason.mean_in.toFixed(1)}"` : `${activeSeason.mean_cm.toFixed(1)}cm`}</span>
                </div>
                {activeSeason.sock && (
                  <div className="flex items-center justify-between gap-4">
                    <span className="text-cyan-300 font-semibold">
                      Socks: {unit === 'in' ? `${activeSeason.sock.trend_in.toFixed(1)}"` : `${activeSeason.sock.trend_cm.toFixed(1)} cm`}
                    </span>
                    <span className="text-slate-400">{activeSeason.sock.trend_pct_shin.toFixed(0)}% shin</span>
                  </div>
                )}
                {activeSeason.sock && (
                  <div className="text-[10.5px] text-slate-400">
                    Striped: {activeSeason.sock.stripes_pct.toFixed(0)}% · Tights: {activeSeason.sock.tights_pct.toFixed(0)}%
                  </div>
                )}
              </div>
            ) : studyMode === 'socks' && activeSeason.sock ? (
              <>
                <div className="flex items-baseline gap-3 font-mono-num">
                  <span className="text-cyan-300 font-semibold text-sm">
                    Trend: {formatVal(getSeasonTrend(activeSeason))}
                  </span>
                  <span className="text-slate-200">Mean: {formatVal(getSeasonVal(activeSeason))}</span>
                </div>
                <div className="font-mono-num text-[11px] text-slate-400">
                  IQR: {formatVal(activeSeason.sock.q25_in * mult)}–{formatVal(activeSeason.sock.q75_in * mult)} · Striped{' '}
                  {activeSeason.sock.stripes_pct.toFixed(0)}% · Tights {activeSeason.sock.tights_pct.toFixed(0)}%
                </div>
              </>
            ) : (
              <>
                <div className="flex items-baseline gap-3 font-mono-num">
                  <span className="text-amber-300 font-semibold text-sm">
                    Trend: {formatVal(getSeasonTrend(activeSeason))}
                  </span>
                  <span className="text-slate-200">Mean: {formatVal(getSeasonVal(activeSeason))}</span>
                </div>
                {metric === 'outseam' && (
                  <div className="font-mono-num text-[11px] text-slate-400">
                    IQR: {formatVal(activeSeason.q25_in * mult)}–{formatVal(activeSeason.q75_in * mult)} · 95% CI: ±
                    {(((activeSeason.ci95_high_in - activeSeason.ci95_low_in) / 2) * mult).toFixed(2)}
                    {unit === 'in' ? '"' : 'cm'} · {activeSeason.n_players} photos
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
