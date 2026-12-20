import React from 'react'

interface ShortsSilhouetteProps {
  season: string
  startYear: number
  outseamIn: number
  sockHeightIn?: number | null
  sockStriped?: boolean
  referenceHeightIn?: number
  playerLabel?: string
  unit: 'in' | 'cm'
  shortestIn: number
  longestIn: number
  eraColor: string
  compact?: boolean
  emphasize?: 'shorts' | 'socks' | 'both'
}

/**
 * Animated anatomical SVG figure scaled to a player's known height, showing
 * BOTH derived basketball shorts outseam AND sock height above the ankle
 * dynamically relative to waist, hip, knee, and ankle landmarks.
 */
export const ShortsSilhouette: React.FC<ShortsSilhouetteProps> = ({
  season,
  startYear,
  outseamIn,
  sockHeightIn = null,
  sockStriped = false,
  referenceHeightIn = 78,
  playerLabel = '6\'6" Reference Player',
  unit,
  shortestIn,
  longestIn,
  eraColor,
  compact = false,
  emphasize = 'both',
}) => {
  const headTopY = 26
  const footBottomY = 414
  const bodySpanPx = footBottomY - headTopY // 388 px
  const pxPerIn = bodySpanPx / referenceHeightIn

  const chinY = headTopY + bodySpanPx * 0.125
  const shoulderY = headTopY + bodySpanPx * 0.175
  const waistY = headTopY + bodySpanPx * 0.425
  const crotchY = headTopY + bodySpanPx * 0.505
  const kneeY = headTopY + bodySpanPx * 0.715
  const ankleY = headTopY + bodySpanPx * 0.955
  const shinPx = ankleY - kneeY

  const clampedOutseam = Math.max(8, Math.min(29, outseamIn))
  const hemY = Math.min(ankleY - 8, waistY + clampedOutseam * pxPerIn)
  const shortestHemY = waistY + shortestIn * pxPerIn
  const longestHemY = waistY + longestIn * pxPerIn

  // Derived sock cuff Y rising up from ankleY toward kneeY
  const hasSock = sockHeightIn !== null && sockHeightIn !== undefined
  const clampedSock = hasSock ? Math.max(0.5, Math.min(19.5, sockHeightIn)) : 0
  const sockCuffY = Math.max(kneeY + 3, ankleY - clampedSock * pxPerIn)

  // Interpolate leg polygon x-edges at sockCuffY for crisp sock silhouette
  const sockT = Math.max(0, Math.min(1, (ankleY - sockCuffY) / Math.max(1, shinPx)))
  const cx = 112
  // Leg outer: ankle cx±21 -> knee cx±23; Leg inner: ankle cx±9 -> knee cx±6
  const sockOuter = 21 + sockT * 2
  const sockInner = 9 - sockT * 3

  const bagginess =
    startYear < 1988
      ? 0.0
      : startYear < 1996
        ? ((startYear - 1988) / 8) * 0.6
        : startYear <= 2012
          ? 0.6 + Math.sin(((startYear - 1996) / 16) * Math.PI) * 0.4
          : Math.max(0.18, 0.65 - ((startYear - 2012) / 14) * 0.48)

  const waistHalfW = 24
  const hemHalfW = 25 + bagginess * 12
  const legInnerGap = Math.max(3, 6.5 - bagginess * 3.5)
  const dropCrotchY = Math.min(hemY - 8, crotchY + bagginess * 18)

  const displayLen = unit === 'in' ? `${outseamIn.toFixed(1)}"` : `${(outseamIn * 2.54).toFixed(1)} cm`
  const displaySock = hasSock
    ? unit === 'in'
      ? `${sockHeightIn.toFixed(1)}"`
      : `${(sockHeightIn * 2.54).toFixed(1)} cm`
    : null
  const pctShin = hasSock ? Math.min(100, (clampedSock * pxPerIn / shinPx) * 100) : 0

  const diffKneeIn = (hemY - kneeY) / pxPerIn
  const diffKneeDisp = unit === 'in' ? `${Math.abs(diffKneeIn).toFixed(1)}"` : `${(Math.abs(diffKneeIn) * 2.54).toFixed(1)} cm`
  const kneeText =
    Math.abs(diffKneeIn) < 0.4
      ? 'At knee'
      : diffKneeIn < 0
        ? `${diffKneeDisp} above knee`
        : `${diffKneeDisp} below knee`

  const shortsOpacity = emphasize === 'socks' ? 0.52 : 1
  const sockOpacity = emphasize === 'shorts' ? 0.85 : 1

  return (
    <div className="relative flex flex-col items-center">
      <svg
        viewBox="0 0 265 440"
        className={compact ? 'w-full max-w-[205px] h-auto' : 'w-full max-w-[255px] h-auto'}
        role="img"
        aria-label={`${season} NBA uniform silhouette: ${displayLen} shorts${displaySock ? `, ${displaySock} socks` : ''}`}
      >
        <defs>
          <linearGradient id={`shortsGrad-${season}-${compact ? 'c' : 'f'}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={eraColor} stopOpacity="0.95" />
            <stop offset="100%" stopColor={eraColor} stopOpacity="0.72" />
          </linearGradient>
          <linearGradient id={`sockGrad-${season}-${compact ? 'c' : 'f'}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#e2f8ff" stopOpacity="0.96" />
            <stop offset="100%" stopColor="#38bdf8" stopOpacity="0.88" />
          </linearGradient>
        </defs>

        <line x1={cx} y1={headTopY - 8} x2={cx} y2={footBottomY + 8} stroke="#2a3140" strokeWidth="1" strokeDasharray="3 4" />
        <line x1="34" y1={footBottomY} x2="220" y2={footBottomY} stroke="#384152" strokeWidth="1.5" />

        {/* Ghost era benchmarks on left side */}
        {emphasize !== 'socks' && (
          <g opacity="0.6">
            <line x1="22" y1={shortestHemY} x2="72" y2={shortestHemY} stroke="#60a5fa" strokeWidth="1" strokeDasharray="2 3" />
            <text x="18" y={shortestHemY + 3} textAnchor="end" className="fill-blue-400 text-[8.5px] font-mono-num">
              MIN
            </text>
            <line x1="22" y1={longestHemY} x2="72" y2={longestHemY} stroke="#f87171" strokeWidth="1" strokeDasharray="2 3" />
            <text x="18" y={longestHemY + 3} textAnchor="end" className="fill-red-400 text-[8.5px] font-mono-num">
              MAX
            </text>
          </g>
        )}

        {/* Anatomical Knee Reference Line */}
        <line x1="44" y1={kneeY} x2="210" y2={kneeY} stroke="#94a3b8" strokeWidth="1" strokeDasharray="4 3" opacity="0.55" />
        <text x="214" y={kneeY + 3} className="fill-slate-400 text-[9px] font-mono-num uppercase tracking-wider">
          Knee
        </text>

        {/* --- Anatomical Human Figure --- */}
        <g fill="#262d3d" stroke="#475569" strokeWidth="1.2">
          <ellipse cx={cx} cy={(headTopY + chinY) / 2 - 1} rx="14.5" ry="18.5" />
          <rect x={cx - 6.5} y={chinY - 2} width="13" height={shoulderY - chinY + 4} rx="4" />
          <path
            d={`M ${cx - 34} ${shoulderY + 4} L ${cx - 46} ${waistY - 6} L ${cx - 43} ${crotchY + 12} L ${cx - 33} ${crotchY + 10} L ${cx - 34} ${waistY - 4} L ${cx - 25} ${shoulderY + 26} Z`}
          />
          <path
            d={`M ${cx + 34} ${shoulderY + 4} L ${cx + 46} ${waistY - 6} L ${cx + 43} ${crotchY + 12} L ${cx + 33} ${crotchY + 10} L ${cx + 34} ${waistY - 4} L ${cx + 25} ${shoulderY + 26} Z`}
          />
          <path
            d={`M ${cx - 23} ${waistY + 10} L ${cx - 4} ${crotchY} L ${cx - 6} ${kneeY} L ${cx - 9} ${ankleY} L ${cx - 21} ${ankleY} L ${cx - 23} ${kneeY} Z`}
          />
          <path
            d={`M ${cx + 23} ${waistY + 10} L ${cx + 4} ${crotchY} L ${cx + 6} ${kneeY} L ${cx + 9} ${ankleY} L ${cx + 21} ${ankleY} L ${cx + 23} ${kneeY} Z`}
          />
        </g>

        {/* --- DYNAMIC ANIMATED BASKETBALL SOCKS --- */}
        {hasSock && (
          <g opacity={sockOpacity} style={{ transition: 'all 220ms cubic-bezier(0.22, 1, 0.36, 1)' }}>
            {/* Left Sock */}
            <path
              d={`M ${cx - sockOuter} ${sockCuffY} L ${cx - sockInner} ${sockCuffY} L ${cx - 9} ${ankleY} L ${cx - 21} ${ankleY} Z`}
              fill={`url(#sockGrad-${season}-${compact ? 'c' : 'f'})`}
              stroke="#22d3ee"
              strokeWidth="1.2"
              strokeLinejoin="round"
            />
            {/* Right Sock */}
            <path
              d={`M ${cx + sockInner} ${sockCuffY} L ${cx + sockOuter} ${sockCuffY} L ${cx + 21} ${ankleY} L ${cx + 9} ${ankleY} Z`}
              fill={`url(#sockGrad-${season}-${compact ? 'c' : 'f'})`}
              stroke="#22d3ee"
              strokeWidth="1.2"
              strokeLinejoin="round"
            />
            {/* Classic 1960s-80s Tube Sock Double Stripes near Cuff */}
            {sockStriped && ankleY - sockCuffY > 14 && (
              <>
                <line x1={cx - sockOuter + 1} y1={sockCuffY + 4} x2={cx - sockInner - 1} y2={sockCuffY + 4} stroke="#0f172a" strokeWidth="2" opacity="0.65" />
                <line x1={cx - sockOuter + 1} y1={sockCuffY + 8.5} x2={cx - sockInner - 1} y2={sockCuffY + 8.5} stroke="#f59e0b" strokeWidth="2" opacity="0.85" />
                <line x1={cx + sockInner + 1} y1={sockCuffY + 4} x2={cx + sockOuter - 1} y2={sockCuffY + 4} stroke="#0f172a" strokeWidth="2" opacity="0.65" />
                <line x1={cx + sockInner + 1} y1={sockCuffY + 8.5} x2={cx + sockOuter - 1} y2={sockCuffY + 8.5} stroke="#f59e0b" strokeWidth="2" opacity="0.85" />
              </>
            )}
          </g>
        )}

        {/* Sneakers (drawn over sock bottom) */}
        <g fill="#1e2430" stroke="#475569" strokeWidth="1.2">
          <path
            d={`M ${cx - 22} ${ankleY - 2} L ${cx - 8} ${ankleY - 2} L ${cx - 6} ${footBottomY} L ${cx - 29} ${footBottomY} Q ${cx - 29} ${footBottomY - 8} ${cx - 22} ${ankleY - 2} Z`}
          />
          <path
            d={`M ${cx + 22} ${ankleY - 2} L ${cx + 8} ${ankleY - 2} L ${cx + 6} ${footBottomY} L ${cx + 29} ${footBottomY} Q ${cx + 29} ${footBottomY - 8} ${cx + 22} ${ankleY - 2} Z`}
          />
        </g>

        {/* Jersey / Singlet */}
        <path
          d={`M ${cx - 28} ${shoulderY} L ${cx - 12} ${shoulderY} Q ${cx} ${shoulderY + 14} ${cx + 12} ${shoulderY} L ${cx + 28} ${shoulderY} L ${cx + 33} ${shoulderY + 14} Q ${cx + 25} ${shoulderY + 28} ${cx + 24} ${waistY + 2} L ${cx - 24} ${waistY + 2} Q ${cx - 25} ${shoulderY + 28} ${cx - 33} ${shoulderY + 14} Z`}
          fill="#1b2230"
          stroke="#64748b"
          strokeWidth="1.4"
        />
        <text
          x={cx}
          y={(shoulderY + waistY) / 2 + 12}
          textAnchor="middle"
          className="fill-slate-400/70 font-display font-bold text-[24px] select-none"
        >
          {String(startYear).slice(2)}
        </text>

        {/* --- DYNAMIC ANIMATED BASKETBALL SHORTS --- */}
        <g opacity={shortsOpacity} style={{ transition: 'all 220ms cubic-bezier(0.22, 1, 0.36, 1)' }}>
          <path
            d={`
              M ${cx - waistHalfW} ${waistY}
              L ${cx + waistHalfW} ${waistY}
              L ${cx + hemHalfW} ${hemY}
              L ${cx + legInnerGap} ${hemY}
              L ${cx} ${dropCrotchY}
              L ${cx - legInnerGap} ${hemY}
              L ${cx - hemHalfW} ${hemY}
              Z
            `}
            fill={`url(#shortsGrad-${season}-${compact ? 'c' : 'f'})`}
            stroke="#fef3c7"
            strokeWidth="1.6"
            strokeLinejoin="round"
            style={{ transition: 'd 220ms ease-out' }}
          />
          <rect x={cx - waistHalfW} y={waistY} width={waistHalfW * 2} height="7" rx="1.5" fill="#f8fafc" fillOpacity="0.22" />
          <line x1={cx - waistHalfW + 3} y1={waistY + 7} x2={cx - hemHalfW + 3.5} y2={hemY - 1} stroke="#fef3c7" strokeWidth="1.5" strokeOpacity="0.45" />
          <line x1={cx + waistHalfW - 3} y1={waistY + 7} x2={cx + hemHalfW - 3.5} y2={hemY - 1} stroke="#fef3c7" strokeWidth="1.5" strokeOpacity="0.45" />
        </g>

        {/* --- RIGHT-SIDE OUTSEAM MEASUREMENT CALIPER --- */}
        <g opacity={emphasize === 'socks' ? 0.55 : 1}>
          <line x1={cx + waistHalfW + 5} y1={waistY} x2="188" y2={waistY} stroke="#f59e0b" strokeWidth="1.2" strokeDasharray="2 2" />
          <line x1={cx + hemHalfW + 4} y1={hemY} x2="188" y2={hemY} stroke="#f59e0b" strokeWidth="1.4" />
          <line x1="176" y1={waistY} x2="176" y2={hemY} stroke="#f59e0b" strokeWidth="2.4" />
          <circle cx="176" cy={waistY} r="3" fill="#f59e0b" />
          <circle cx="176" cy={hemY} r="3.5" fill="#f59e0b" />
          <rect x="184" y={(waistY + hemY) / 2 - 13} width="74" height="26" rx="6" fill="#171d28" stroke="#f59e0b" strokeWidth="1.2" />
          <text x="221" y={(waistY + hemY) / 2 + 4} textAnchor="middle" className="fill-amber-300 font-mono-num font-semibold text-[12px]">
            {displayLen}
          </text>
        </g>

        {/* --- RIGHT-SIDE LOWER SOCK HEIGHT CALIPER --- */}
        {hasSock && displaySock && (
          <g opacity={emphasize === 'shorts' ? 0.78 : 1}>
            <line x1={cx + sockOuter + 4} y1={sockCuffY} x2="188" y2={sockCuffY} stroke="#22d3ee" strokeWidth="1.4" />
            <line x1={cx + 23} y1={ankleY} x2="188" y2={ankleY} stroke="#22d3ee" strokeWidth="1.2" strokeDasharray="2 2" />
            <line x1="176" y1={sockCuffY} x2="176" y2={ankleY} stroke="#22d3ee" strokeWidth="2.4" />
            <circle cx="176" cy={sockCuffY} r="3.5" fill="#22d3ee" />
            <circle cx="176" cy={ankleY} r="3" fill="#22d3ee" />
            <rect
              x="184"
              y={Math.min(ankleY - 22, Math.max(kneeY + 14, (sockCuffY + ankleY) / 2 - 12))}
              width="74"
              height="24"
              rx="6"
              fill="#0d1b24"
              stroke="#22d3ee"
              strokeWidth="1.2"
            />
            <text
              x="221"
              y={Math.min(ankleY - 22, Math.max(kneeY + 14, (sockCuffY + ankleY) / 2 - 12)) + 16}
              textAnchor="middle"
              className="fill-cyan-300 font-mono-num font-semibold text-[11.5px]"
            >
              {displaySock}
            </text>
          </g>
        )}

        {/* Height scale indicator on far left */}
        <g opacity="0.5">
          <line x1="36" y1={headTopY} x2="46" y2={headTopY} stroke="#94a3b8" strokeWidth="1" />
          <line x1="41" y1={headTopY} x2="41" y2={footBottomY} stroke="#94a3b8" strokeWidth="1" strokeDasharray="2 4" />
          <text
            x="33"
            y={(headTopY + waistY) / 2}
            textAnchor="middle"
            transform={`rotate(-90 33 ${(headTopY + waistY) / 2})`}
            className="fill-slate-400 text-[9px] font-mono-num"
          >
            {Math.floor(referenceHeightIn / 12)}&apos;{Math.round(referenceHeightIn % 12)}&quot; SCALE
          </text>
        </g>
      </svg>

      <div className="mt-1 text-center">
        <div className="flex flex-wrap items-center justify-center gap-x-2 text-xs font-mono-num font-medium">
          <span className="text-amber-300/90">{kneeText}</span>
          {hasSock && (
            <span className="text-cyan-300/90">· Sock {pctShin.toFixed(0)}% shin</span>
          )}
        </div>
        <div className="text-[11px] text-slate-400 mt-0.5">{playerLabel}</div>
      </div>
    </div>
  )
}
