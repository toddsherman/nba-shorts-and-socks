import React from 'react'
import { ExternalLink, Eye, Ruler, Sparkles } from 'lucide-react'
import type { PlayerObservation, StudyMode } from '../types'
import { formatLicenseBadge, getPhotoSrc, sourcePlatformName } from '../utils/license'

interface PlayerPhotoCardProps {
  player: PlayerObservation
  unit: 'in' | 'cm'
  showOverlay: boolean
  isFocused: boolean
  onFocus: () => void
  onOpenModal: () => void
  studyMode?: StudyMode
}

const SKELETON_EDGES: [string, string][] = [
  ['neck', 'left_shoulder'],
  ['neck', 'right_shoulder'],
  ['neck', 'root'],
  ['root', 'left_hip'],
  ['root', 'right_hip'],
  ['left_hip', 'left_knee'],
  ['left_knee', 'left_ankle'],
  ['right_hip', 'right_knee'],
  ['right_knee', 'right_ankle'],
]

export const PlayerOverlaySvg: React.FC<{
  player: PlayerObservation
  unit: 'in' | 'cm'
  studyMode?: StudyMode
}> = ({ player, unit, studyMode = 'shorts' }) => {
  const ov = player.overlay
  if (!ov) return null
  const [sx1, , sx2] = ov.shorts_box_1000
  const caliperX = Math.min(960, sx2 + 34)
  const polyPoints = ov.shorts_polygon_1000.map(([x, y]) => `${x},${y}`).join(' ')
  const label = unit === 'in' ? `${player.outseam_in.toFixed(1)}"` : `${player.outseam_cm.toFixed(1)}cm`

  const sock = player.sock
  const sockOv = sock?.overlay
  const sockLabel = sock
    ? unit === 'in'
      ? `${sock.sock_height_in.toFixed(1)}"`
      : `${sock.sock_height_cm.toFixed(1)}cm`
    : null
  const showShortsDim = studyMode === 'socks'

  return (
    <svg
      viewBox="0 0 1000 1000"
      preserveAspectRatio="none"
      className="pointer-events-none absolute inset-0 h-full w-full"
    >
      {/* Target person crop frame */}
      <rect
        x={ov.crop_box_1000[0]}
        y={ov.crop_box_1000[1]}
        width={ov.crop_box_1000[2] - ov.crop_box_1000[0]}
        height={ov.crop_box_1000[3] - ov.crop_box_1000[1]}
        fill="none"
        stroke="#38bdf8"
        strokeOpacity="0.32"
        strokeWidth="3"
        strokeDasharray="12 8"
      />

      {/* SAM3.1 Shorts Segmentation Mask Contour */}
      {polyPoints && (
        <polygon
          points={polyPoints}
          fill="#f59e0b"
          fillOpacity={showShortsDim ? 0.14 : 0.30}
          stroke="#fbbf24"
          strokeOpacity={showShortsDim ? 0.45 : 1}
          strokeWidth={showShortsDim ? 3 : 5}
          strokeLinejoin="round"
        />
      )}

      {/* SAM3.1 Sock Segmentation Mask Contours (Cyan) */}
      {sockOv &&
        sockOv.sock_polygons_1000.map((poly, idx) => {
          const pts = poly.map(([x, y]) => `${x},${y}`).join(' ')
          if (!pts) return null
          return (
            <polygon
              key={`sock-poly-${idx}`}
              points={pts}
              fill="#22d3ee"
              fillOpacity={studyMode === 'shorts' ? 0.25 : 0.42}
              stroke="#67e8f9"
              strokeWidth={studyMode === 'shorts' ? 3.5 : 5.5}
              strokeLinejoin="round"
            />
          )
        })}

      {/* 3D Pose Ensemble Skeleton (ViTPose+ Huge + RTMW3D-X + Apple Vision) */}
      {SKELETON_EDGES.map(([a, b]) => {
        const pa = ov.joints_1000[a]
        const pb = ov.joints_1000[b]
        if (!pa || !pb) return null
        return (
          <line
            key={`${a}-${b}`}
            x1={pa[0]}
            y1={pa[1]}
            x2={pb[0]}
            y2={pb[1]}
            stroke="#34d399"
            strokeOpacity="0.68"
            strokeWidth="4"
          />
        )
      })}
      {Object.entries(ov.joints_1000).map(([k, [jx, jy]]) => (
        <circle key={k} cx={jx} cy={jy} r="6.5" fill="#34d399" stroke="#0e1116" strokeWidth="2.5" />
      ))}

      {/* Sock Top Cuff Markers */}
      {sockOv &&
        sockOv.cuff_pts_1000.map(([cx, cy], idx) => (
          <circle
            key={`cuff-${idx}`}
            cx={cx}
            cy={cy}
            r={studyMode === 'shorts' ? 8 : 11}
            fill="#f43f5e"
            stroke="#ffffff"
            strokeWidth="3"
          />
        ))}

      {/* Waistband & Hem Measurement Lines */}
      {!showShortsDim && (
        <>
          <line x1={Math.max(10, sx1 - 24)} y1={ov.waist_y_1000} x2={caliperX} y2={ov.waist_y_1000} stroke="#fbbf24" strokeWidth="4" />
          <line x1={Math.max(10, sx1 - 24)} y1={ov.hem_y_1000} x2={caliperX} y2={ov.hem_y_1000} stroke="#fbbf24" strokeWidth="4" />
          <line x1={caliperX - 6} y1={ov.waist_y_1000} x2={caliperX - 6} y2={ov.hem_y_1000} stroke="#fbbf24" strokeWidth="5" />
        </>
      )}

      {/* Knee Reference Line */}
      {ov.knee_y_1000 !== null && (
        <line
          x1={Math.max(10, sx1 - 30)}
          y1={ov.knee_y_1000}
          x2={Math.min(990, sx2 + 30)}
          y2={ov.knee_y_1000}
          stroke="#f87171"
          strokeWidth="3.5"
          strokeDasharray="10 7"
          strokeOpacity="0.82"
        />
      )}

      {/* Head-to-Foot Height Calibration Markers */}
      <line
        x1={Math.max(20, ov.crop_box_1000[0] + 12)}
        y1={ov.head_top_y_1000}
        x2={Math.max(20, ov.crop_box_1000[0] + 12)}
        y2={ov.foot_bottom_y_1000}
        stroke="#38bdf8"
        strokeWidth="4"
        strokeOpacity="0.65"
      />

      {/* Outseam Callout Label */}
      {!showShortsDim && (
        <g transform={`translate(${Math.min(790, Math.max(40, sx2 + 12))}, ${Math.max(60, (ov.waist_y_1000 + ov.hem_y_1000) / 2 - 22)})`}>
          <rect x="0" y="0" width="165" height="48" rx="10" fill="#0e1116" fillOpacity="0.88" stroke="#fbbf24" strokeWidth="3" />
          <text x="82" y="33" textAnchor="middle" fill="#fde68a" fontSize="28" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
            {label}
          </text>
        </g>
      )}

      {/* Sock Callout Label */}
      {sockOv && sockLabel && sockOv.cuff_pts_1000.length > 0 && (studyMode === 'socks' || studyMode === 'both') && (
        <g
          transform={`translate(${Math.min(790, Math.max(40, sockOv.cuff_pts_1000[0][0] + 28))}, ${Math.min(
            930,
            Math.max(80, sockOv.cuff_pts_1000[0][1] - 24),
          )})`}
        >
          <rect x="0" y="0" width="165" height="48" rx="10" fill="#081a24" fillOpacity="0.92" stroke="#22d3ee" strokeWidth="3" />
          <text x="82" y="33" textAnchor="middle" fill="#67e8f9" fontSize="28" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
            {sockLabel}
          </text>
        </g>
      )}
    </svg>
  )
}

export const PlayerPhotoCard: React.FC<PlayerPhotoCardProps> = ({
  player,
  unit,
  showOverlay,
  isFocused,
  onFocus,
  onOpenModal,
  studyMode = 'shorts',
}) => {
  const photoSrc = getPhotoSrc(player)
  if (!player.photo_licensed || !photoSrc) return null

  const derivedLen = unit === 'in' ? `${player.outseam_in.toFixed(1)}"` : `${player.outseam_cm.toFixed(1)} cm`
  const sock = player.sock
  const sockLen = sock
    ? unit === 'in'
      ? `${sock.sock_height_in.toFixed(1)}"`
      : `${sock.sock_height_cm.toFixed(1)} cm`
    : null
  const licenseBadge = formatLicenseBadge(player.license)
  const platformName = sourcePlatformName(player.source_url)
  const attributionTitle = [player.artist, player.license, platformName].filter(Boolean).join(' · ')

  const activeConf = studyMode === 'socks' && sock ? sock.confidence : player.confidence
  const confBadge =
    activeConf === 'high'
      ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
      : activeConf === 'medium'
        ? 'bg-amber-500/15 text-amber-300 border-amber-500/30'
        : 'bg-slate-500/20 text-slate-300 border-slate-500/30'

  return (
    <div
      onClick={onFocus}
      className={`group relative flex flex-col overflow-hidden rounded-xl border transition-all cursor-pointer ${
        isFocused
          ? studyMode === 'socks'
            ? 'border-cyan-400/80 bg-[#15212d] shadow-[0_0_24px_rgba(34,211,238,0.16)]'
            : 'border-amber-400/80 bg-[#181f2c] shadow-[0_0_24px_rgba(245,158,11,0.16)]'
          : 'border-slate-800 bg-[#141923] hover:border-slate-600/80'
      }`}
    >
      <div className="relative flex aspect-[3/4] w-full items-center justify-center overflow-hidden bg-[#0b0e14]">
        <div
          className="relative max-h-full max-w-full"
          style={{
            aspectRatio:
              player.img_width && player.img_height ? `${player.img_width} / ${player.img_height}` : '3 / 4',
          }}
        >
          <img
            src={photoSrc}
            alt={`${player.player_name} (${player.season})`}
            loading="lazy"
            referrerPolicy="no-referrer"
            onError={(e) => {
              const img = e.currentTarget
              if (player.image_url && img.src !== player.image_url) {
                img.src = player.image_url
              }
            }}
            className="block h-full w-full object-contain"
          />
          {showOverlay && player.overlay && <PlayerOverlaySvg player={player} unit={unit} studyMode={studyMode} />}
        </div>

        {/* Top-left Derived Metric Pill(s) */}
        <div className="absolute left-2.5 top-2.5 flex flex-col gap-1">
          {studyMode === 'socks' && sockLen ? (
            <div className="flex items-center gap-1.5 rounded-md border border-cyan-400/50 bg-[#081722]/90 px-2.5 py-1 backdrop-blur-sm">
              <Ruler className="h-3.5 w-3.5 text-cyan-400" />
              <span className="font-mono-num text-sm font-bold text-cyan-300">{sockLen}</span>
              <span className="font-mono-num text-[10px] text-cyan-200/75">sock</span>
            </div>
          ) : (
            <div className="flex items-center gap-1.5 rounded-md border border-amber-400/40 bg-[#0e1116]/85 px-2.5 py-1 backdrop-blur-sm">
              <Ruler className="h-3.5 w-3.5 text-amber-400" />
              <span className="font-mono-num text-sm font-bold text-amber-300">{derivedLen}</span>
            </div>
          )}

          {studyMode !== 'socks' && sockLen && (
            <div className="inline-flex w-fit items-center gap-1 rounded border border-cyan-400/35 bg-[#081722]/85 px-1.5 py-0.5 font-mono-num text-[10.5px] font-semibold text-cyan-300 backdrop-blur-sm">
              Sock {sockLen}
            </div>
          )}
          {studyMode === 'socks' && (
            <div className="inline-flex w-fit items-center gap-1 rounded border border-amber-400/30 bg-[#0e1116]/85 px-1.5 py-0.5 font-mono-num text-[10.5px] text-amber-300/90 backdrop-blur-sm">
              Shorts {derivedLen}
            </div>
          )}
        </div>

        {/* Top-right Inspect Button */}
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation()
            onOpenModal()
          }}
          title="Inspect photo & 3D CV breakdown"
          className="absolute right-2.5 top-2.5 rounded-md border border-slate-700/80 bg-[#0e1116]/80 p-1.5 text-slate-300 opacity-85 transition hover:border-amber-400/60 hover:text-amber-300"
        >
          <Eye className="h-3.5 w-3.5" />
        </button>

        {/* Bottom-left Height Pill */}
        <div className="absolute bottom-2 left-2.5 rounded bg-[#0e1116]/85 px-2 py-0.5 font-mono-num text-[11px] text-slate-200 backdrop-blur-sm">
          HT {player.height_display} ·{' '}
          {studyMode === 'socks' && sock ? `${sock.pct_shin.toFixed(0)}% shin` : `${player.pct_height.toFixed(1)}%`}
        </div>
      </div>

      {/* Metadata Body */}
      <div className="flex flex-1 flex-col justify-between p-3">
        <div>
          <div className="flex items-start justify-between gap-2">
            <h4 className="font-display text-lg font-bold leading-tight tracking-wide text-white">
              {player.player_name}
            </h4>
            <span className={`shrink-0 rounded border px-1.5 py-0.5 text-[10px] font-mono-num uppercase ${confBadge}`}>
              {activeConf}
            </span>
          </div>
          <p className="mt-0.5 truncate text-xs text-slate-400">
            {player.team || 'NBA'} {player.honors[0] ? `· ${player.honors[0]}` : ''}
          </p>
        </div>

        <div className="mt-2 flex flex-wrap items-center gap-1 font-mono-num text-[10px]">
          <span className="rounded bg-slate-800/90 px-1.5 py-0.5 text-slate-300 capitalize">
            {player.pose.replace(/_/g, ' ').split(' ')[0]}
          </span>
          {studyMode === 'socks' && sock ? (
            <>
              {sock.has_3d_pose && sock.tibia_pitch_deg !== null && (
                <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-cyan-300">
                  3D shin {sock.tibia_pitch_deg.toFixed(0)}°
                </span>
              )}
              {sock.has_stripes && (
                <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-amber-300">Striped</span>
              )}
              {sock.wearing_tights && (
                <span className="rounded bg-violet-500/20 px-1.5 py-0.5 text-violet-300">Tights</span>
              )}
            </>
          ) : (
            <>
              {player.has_3d_pose && player.thigh_pitch_deg !== null && (
                <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-sky-300">
                  3D {player.thigh_pitch_deg.toFixed(0)}°
                </span>
              )}
              {Math.abs(player.pose_correction_in) >= 0.25 && (
                <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-emerald-300">
                  {player.pose_correction_in > 0 ? '+' : ''}
                  {unit === 'in'
                    ? `${player.pose_correction_in.toFixed(1)}"`
                    : `${(player.pose_correction_in * 2.54).toFixed(1)}cm`}{' '}
                  adj
                </span>
              )}
              {sock?.has_stripes && (
                <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-cyan-300">Striped</span>
              )}
            </>
          )}
        </div>

        <div className="mt-2 flex items-center justify-between border-t border-slate-800/90 pt-2 text-[11px] text-slate-400">
          <span className="flex items-center gap-1 font-mono-num">
            {studyMode === 'socks' && sock ? (
              sock.above_shoe_in !== null ? (
                <>
                  {unit === 'in' ? `${sock.above_shoe_in.toFixed(1)}"` : `${(sock.above_shoe_in * 2.54).toFixed(1)} cm`} above shoe
                </>
              ) : (
                <>{sock.pct_shin.toFixed(0)}% of shin</>
              )
            ) : player.hem_to_knee_in !== null ? (
              player.hem_to_knee_in < -0.4 ? (
                <>
                  {unit === 'in'
                    ? `${Math.abs(player.hem_to_knee_in).toFixed(1)}"`
                    : `${(Math.abs(player.hem_to_knee_in) * 2.54).toFixed(1)} cm`}{' '}
                  above knee
                </>
              ) : player.hem_to_knee_in > 0.4 ? (
                <>
                  {unit === 'in'
                    ? `${player.hem_to_knee_in.toFixed(1)}"`
                    : `${(player.hem_to_knee_in * 2.54).toFixed(1)} cm`}{' '}
                  below knee
                </>
              ) : (
                <>At knee line</>
              )
            ) : (
              <>{player.scale_method.replace(/_/g, ' ')}</>
            )}
          </span>
          {player.source_url ? (
            <a
              href={player.source_url}
              target="_blank"
              rel="noreferrer"
              onClick={(e) => e.stopPropagation()}
              className="inline-flex shrink-0 items-center gap-1 rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono-num text-[9.5px] font-medium text-emerald-300 transition hover:border-emerald-400/60 hover:text-emerald-200"
              title={attributionTitle}
            >
              <span>{licenseBadge}</span>
              <ExternalLink className="h-2.5 w-2.5" />
            </a>
          ) : (
            <span
              className="inline-flex shrink-0 items-center rounded border border-emerald-500/25 bg-emerald-500/10 px-1.5 py-0.5 font-mono-num text-[9.5px] text-emerald-300"
              title={attributionTitle}
            >
              {licenseBadge}
            </span>
          )}
        </div>

        {isFocused && (
          <div className={`mt-2 flex items-center gap-1 text-[10.5px] font-medium ${studyMode === 'socks' ? 'text-cyan-300' : 'text-amber-300'}`}>
            <Sparkles className="h-3 w-3" /> Shown on silhouette scale
          </div>
        )}
      </div>
    </div>
  )
}
