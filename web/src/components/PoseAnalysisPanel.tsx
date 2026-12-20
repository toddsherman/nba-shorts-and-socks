import React from 'react'
import { Activity, CheckCircle2, Compass, Users } from 'lucide-react'
import type { PoseAnalysisSummary } from '../types'
import { formatLicenseBadge, getPhotoSrc } from '../utils/license'

interface PoseAnalysisPanelProps {
  poseAnalysis: PoseAnalysisSummary
  unit: 'in' | 'cm'
  onJumpToSeason: (seasonStr: string) => void
  mode?: 'shorts' | 'socks'
}

const POSE_COLORS: Record<string, string> = {
  standing_upright: '#38bdf8',
  walking_jogging: '#34d399',
  dribbling_crouching: '#f59e0b',
  jumping_shooting: '#a78bfa',
}

export const PoseAnalysisPanel: React.FC<PoseAnalysisPanelProps> = ({
  poseAnalysis,
  unit,
  onJumpToSeason,
  mode = 'shorts',
}) => {
  const isSocks = mode === 'socks'
  const mult = unit === 'in' ? 1 : 2.54
  const fmtSigned = (v: number) => `${v >= 0 ? '+' : ''}${(v * mult).toFixed(2)}${unit === 'in' ? '"' : ' cm'}`
  const fmtLen = (v: number) => (unit === 'in' ? `${v.toFixed(1)}"` : `${(v * 2.54).toFixed(1)} cm`)

  const maxBias = Math.max(
    isSocks ? 0.5 : 1.2,
    ...poseAnalysis.buckets.flatMap((b) => [Math.abs(b.raw_2d_bias_in), Math.abs(b.corrected_3d_bias_in)]),
  )

  return (
    <section className="rounded-2xl border border-slate-800/90 bg-[#131822] p-5 sm:p-6 space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <div className={`flex items-center gap-2 text-xs font-mono-num uppercase tracking-widest ${isSocks ? 'text-cyan-400' : 'text-sky-400'}`}>
            <Compass className="h-4 w-4" />
            {isSocks ? '3D Camera-Space Tibia-Axis Sock Correction' : '3D Camera-Space Body-Position Correction'}
          </div>
          <h2 className="mt-1 font-display text-2xl sm:text-3xl font-bold tracking-wide text-white">
            {isSocks
              ? 'Accounting for Striding, Crouching & Jumping Shins'
              : 'Accounting for Crouching, Striding & Jumping Poses'}
          </h2>
          <p className="mt-1 max-w-3xl text-xs sm:text-sm text-slate-400">
            {isSocks
              ? 'Because a sock lies along the rigid tibia bone (ankle to knee), blending the pitch-invariant shin ratio with 3D camera-space tibia un-foreshortening eliminates pose distortion across standing, crouching, striding, and mid-air shots — keeping bias within ±0.14" across all four body positions.'
              : 'In raw 2D photography, players crouching on defense or striding toward the camera suffer out-of-plane thigh foreshortening and vertical height compression. Using native 3D skeleton kinematics transformed into camera space, each photo is individually corrected for thigh pitch, torso lean, and knee flexion.'}
          </p>
        </div>

        <div className="grid grid-cols-2 gap-2.5 font-mono-num text-xs shrink-0">
          <div className="rounded-xl border border-slate-800 bg-[#0e131c] px-3.5 py-2.5">
            <div className="text-[10px] text-slate-400 uppercase">{isSocks ? '3D Tibia Locked' : '3D Pose Locked'}</div>
            <div className="mt-0.5 text-lg font-bold text-sky-300">{poseAnalysis.pct_with_3d_pose.toFixed(0)}%</div>
            <div className="text-[10px] text-slate-500">camera-space joints</div>
          </div>
          <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2.5">
            <div className="text-[10px] text-emerald-300/80 uppercase">Cross-Pose Spread</div>
            <div className="mt-0.5 text-lg font-bold text-emerald-300">
              {fmtLen(poseAnalysis.across_pose_spread_2d_in)} → {fmtLen(poseAnalysis.across_pose_spread_3d_in)}
            </div>
            <div className="text-[10px] text-emerald-200/70">max−min pose gap</div>
          </div>
        </div>
      </div>

      {/* Body Position Kinematic Table + Raw 2D vs 3D Bias Bars */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.25fr_1fr]">
        <div className="space-y-3">
          <div className="flex items-center justify-between text-xs font-mono-num text-slate-400">
            <span className="flex items-center gap-1.5 text-slate-200 font-semibold">
              <Activity className={`h-3.5 w-3.5 ${isSocks ? 'text-cyan-400' : 'text-amber-400'}`} />
              Era-Detrended Bias by Body Position (Closer to 0 = Better)
            </span>
            <span>Raw 2D vs. 3D Corrected</span>
          </div>

          <div className="space-y-3">
            {poseAnalysis.buckets.map((b) => {
              const color = POSE_COLORS[b.pose] || '#94a3b8'
              const rawPct = Math.min(48, (Math.abs(b.raw_2d_bias_in) / maxBias) * 48)
              const corPct = Math.min(48, (Math.abs(b.corrected_3d_bias_in) / maxBias) * 48)
              return (
                <div key={b.pose} className="rounded-xl border border-slate-800/90 bg-[#0f141d] p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: color }} />
                      <span className="font-semibold text-sm text-white">{b.label}</span>
                      <span className="font-mono-num text-xs text-slate-400">
                        n={b.count} ({b.pct_total.toFixed(0)}%)
                      </span>
                    </div>
                    <div className="flex items-center gap-3 font-mono-num text-[11px] text-slate-400">
                      {isSocks ? (
                        <span>Tibia Pitch {(b.avg_tibia_pitch_deg ?? 0).toFixed(1)}°</span>
                      ) : (
                        <>
                          <span>Pitch {(b.avg_thigh_pitch_deg ?? 0).toFixed(1)}°</span>
                          <span>Knee {(b.avg_knee_angle_deg ?? 160).toFixed(0)}°</span>
                          <span>Crouch {((b.avg_crouch_ratio ?? 0.98) * 100).toFixed(0)}%</span>
                        </>
                      )}
                    </div>
                  </div>

                  <div className="mt-3 space-y-1.5 font-mono-num text-[11px]">
                    <div className="grid grid-cols-[68px_1fr_64px] items-center gap-2">
                      <span className="text-slate-400">Raw 2D</span>
                      <div className="relative h-2.5 rounded bg-slate-800/90">
                        <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-500/80" />
                        <div
                          className="absolute top-0.5 bottom-0.5 rounded bg-slate-400/75"
                          style={{
                            left: b.raw_2d_bias_in >= 0 ? '50%' : `${50 - rawPct}%`,
                            width: `${Math.max(1.5, rawPct)}%`,
                          }}
                        />
                      </div>
                      <span className="text-right text-slate-300">{fmtSigned(b.raw_2d_bias_in)}</span>
                    </div>

                    <div className="grid grid-cols-[68px_1fr_64px] items-center gap-2">
                      <span className="text-emerald-300 font-medium">{isSocks ? '3D Tibia' : '3D Pose'}</span>
                      <div className="relative h-2.5 rounded bg-slate-800/90">
                        <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-500/80" />
                        <div
                          className="absolute top-0.5 bottom-0.5 rounded"
                          style={{
                            backgroundColor: color,
                            left: b.corrected_3d_bias_in >= 0 ? '50%' : `${50 - corPct}%`,
                            width: `${Math.max(1.5, corPct)}%`,
                          }}
                        />
                      </div>
                      <span className="text-right font-semibold text-white">{fmtSigned(b.corrected_3d_bias_in)}</span>
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
        </div>

        {/* Same-Player Multi-Pose Consistency Validation */}
        <div className="flex flex-col justify-between rounded-xl border border-slate-800/90 bg-[#0f141d] p-4 space-y-4">
          <div>
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-mono-num text-xs font-semibold text-emerald-300">
                <Users className="h-4 w-4" />
                SAME-PLAYER MULTI-POSE CONSISTENCY
              </span>
              <span className="font-mono-num text-[11px] text-slate-400">
                {poseAnalysis.multi_sample_groups} player-seasons ({poseAnalysis.multi_sample_observations} photos)
              </span>
            </div>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
              Measuring the <strong className="text-slate-200">exact same player</strong> in the{' '}
              <strong className="text-slate-200">same season</strong> across multiple photographs and body positions directly
              tests pose invariance: mean within-player SD is{' '}
              <span className="font-mono-num text-emerald-300 font-semibold">
                ±{fmtLen(poseAnalysis.intra_player_mean_std_3d_in)}
              </span>{' '}
              (vs. raw 2D ±{fmtLen(poseAnalysis.intra_player_mean_std_2d_in)}).
            </p>
          </div>

          <div className="space-y-3">
            {poseAnalysis.examples.slice(0, 3).map((ex) => (
              <div
                key={`${ex.season}-${ex.player_name}`}
                onClick={() => onJumpToSeason(ex.season)}
                className={`cursor-pointer rounded-lg border border-slate-800 bg-[#141a26] p-3 transition ${
                  isSocks ? 'hover:border-cyan-400/50' : 'hover:border-amber-400/50'
                }`}
              >
                <div className="flex items-center justify-between text-xs">
                  <div>
                    <span className="font-semibold text-white">{ex.player_name}</span>{' '}
                    <span className={`font-mono-num ${isSocks ? 'text-cyan-300' : 'text-amber-300'}`}>{ex.season}</span>{' '}
                    <span className="font-mono-num text-slate-400">({ex.height_display})</span>
                  </div>
                  <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 px-2 py-0.5 font-mono-num text-[10.5px] text-emerald-300">
                    <CheckCircle2 className="h-3 w-3" />
                    spread {fmtLen(ex.spread_3d_in)}
                  </span>
                </div>
                <div className="mt-2 grid grid-cols-2 sm:grid-cols-3 gap-2">
                  {ex.samples
                    .filter((sm) => sm.photo_licensed !== false && Boolean(getPhotoSrc(sm)))
                    .slice(0, 3)
                    .map((sm) => {
                      const src = getPhotoSrc(sm)
                      if (!src) return null
                      return (
                        <div key={sm.id} className="flex items-center gap-2 rounded bg-[#0d1119] p-1.5" title={formatLicenseBadge(sm.license)}>
                          <img
                            src={src}
                            alt={ex.player_name}
                            loading="lazy"
                            referrerPolicy="no-referrer"
                            onError={(e) => {
                              const img = e.currentTarget
                              if (sm.image_url && img.src !== sm.image_url) img.src = sm.image_url
                            }}
                            className={`h-12 w-9 rounded object-cover shrink-0 ${isSocks ? 'object-bottom' : 'object-top'}`}
                          />
                          <div className="min-w-0 font-mono-num text-[10px]">
                            <div className="truncate text-slate-300 capitalize">{sm.pose.replace(/_/g, ' ').split(' ')[0]}</div>
                            <div className={`font-bold ${isSocks ? 'text-cyan-300' : 'text-amber-300'}`}>{fmtLen(sm.outseam_in)}</div>
                            <div className="text-slate-500">
                              {sm.thigh_pitch_deg !== null ? `${sm.thigh_pitch_deg.toFixed(0)}° ${isSocks ? 'shin' : 'pitch'}` : '2D ref'}
                            </div>
                          </div>
                        </div>
                      )
                    })}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  )
}
