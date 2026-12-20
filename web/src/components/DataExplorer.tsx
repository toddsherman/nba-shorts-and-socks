import React, { useEffect, useMemo, useState } from 'react'
import {
  BookOpen,
  Camera,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  ExternalLink,
  Search,
  ShieldCheck,
  Table,
} from 'lucide-react'
import type { DatasetPayload, LedgerRow } from '../types'
import { formatLicenseBadge } from '../utils/license'

const GITHUB_REPO_URL = 'https://github.com/toddsherman/nba-shorts-and-socks'
const GITHUB_WRITEUP_URL = 'https://github.com/toddsherman/nba-shorts-and-socks/blob/main/WRITEUP.md'

interface DataExplorerProps {
  dataset: DatasetPayload
  unit: 'in' | 'cm'
  onJumpToSeason: (seasonStr: string) => void
  onInspectPlayer?: (seasonStr: string, obsId: string) => void
}

export const DataExplorer: React.FC<DataExplorerProps> = ({
  dataset,
  unit,
  onJumpToSeason,
  onInspectPlayer,
}) => {
  const [query, setQuery] = useState('')
  const [decade, setDecade] = useState<string>('all')
  const [posFilter, setPosFilter] = useState<string>('all')
  const [sockOnly, setSockOnly] = useState(false)
  const [licensedOnly, setLicensedOnly] = useState(false)
  const [showWriteup, setShowWriteup] = useState(false)
  const [page, setPage] = useState(0)
  const [lazyRows, setLazyRows] = useState<LedgerRow[] | null>(null)
  const pageSize = 20

  useEffect(() => {
    if (dataset.schema_version && dataset.schema_version >= 3) {
      fetch(`${import.meta.env.BASE_URL}data/ledger_index.json`)
        .then((r) => (r.ok ? r.json() : null))
        .then((rows: LedgerRow[] | null) => {
          if (rows) setLazyRows(rows)
        })
        .catch(() => {})
    }
  }, [dataset.schema_version])

  const allRows: LedgerRow[] = useMemo(() => {
    if (lazyRows) return lazyRows
    const rows: LedgerRow[] = []
    for (const s of dataset.seasons) {
      for (const p of s.players ?? []) {
        rows.push({
          id: p.id,
          season: p.season,
          start_year: p.start_year,
          player_name: p.player_name,
          team: p.team,
          pos: p.pos,
          mp: p.mp,
          height_in: p.height_in,
          height_display: p.height_display,
          photo_licensed: Boolean(p.photo_licensed),
          image_url: p.photo_licensed ? p.image_url : null,
          thumb_url: p.photo_licensed ? p.thumb_url : null,
          source_url: p.photo_licensed ? p.source_url : null,
          file_title: p.photo_licensed ? p.file_title : null,
          license: p.photo_licensed ? p.license : null,
          artist: p.photo_licensed ? p.artist : null,
          outseam_in: p.outseam_in,
          outseam_cm: p.outseam_cm,
          outseam_2d_raw_in: p.outseam_2d_raw_in,
          pose_correction_in: p.pose_correction_in,
          pct_height: p.pct_height,
          hem_to_knee_in: p.hem_to_knee_in,
          sock_height_in: p.sock?.sock_height_in ?? null,
          sock_height_cm: p.sock?.sock_height_cm ?? null,
          sock_pct_shin: p.sock?.pct_shin ?? null,
          sock_above_shoe_in: p.sock?.above_shoe_in ?? null,
          sock_tibia_pitch_deg: p.sock?.tibia_pitch_deg ?? null,
          sock_pose_correction_in: p.sock?.pose_correction_in ?? null,
          wearing_tights: p.sock?.wearing_tights ?? null,
          has_stripes: p.sock?.has_stripes ?? null,
          pose: p.pose,
          has_3d_pose: p.has_3d_pose,
          thigh_pitch_deg: p.thigh_pitch_deg,
          crouch_ratio_3d: p.crouch_ratio_3d,
          confidence: p.confidence,
          scale_method: p.scale_method,
        })
      }
    }
    return rows
  }, [dataset, lazyRows])

  const licensedCount = useMemo(
    () => dataset.summary.total_licensed_photos ?? allRows.filter((r) => r.photo_licensed).length,
    [dataset.summary.total_licensed_photos, allRows],
  )

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return allRows.filter((r) => {
      if (decade !== 'all') {
        const dStart = Number(decade)
        if (r.start_year < dStart || r.start_year >= dStart + 10) return false
      }
      if (posFilter !== 'all' && (r.pos || '') !== posFilter) return false
      if (sockOnly && (r.sock_height_in === null || r.sock_height_in === undefined)) return false
      if (licensedOnly && !r.photo_licensed) return false
      if (!q) return true
      return (
        r.player_name.toLowerCase().includes(q) ||
        r.season.toLowerCase().includes(q) ||
        (r.team || '').toLowerCase().includes(q)
      )
    })
  }, [allRows, query, decade, posFilter, sockOnly, licensedOnly])

  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize))
  const visible = filtered.slice(page * pageSize, (page + 1) * pageSize)

  const exportCsv = () => {
    const headers = [
      'season',
      'start_year',
      'player_name',
      'team',
      'pos',
      'minutes_played',
      'height_display',
      'height_in',
      'derived_outseam_in',
      'derived_outseam_cm',
      'raw_2d_outseam_in',
      'pose_correction_in',
      'shorts_pct_height',
      'hem_to_knee_in',
      'sock_height_in',
      'sock_height_cm',
      'sock_pct_shin',
      'sock_above_shoe_in',
      'sock_tibia_pitch_deg',
      'wearing_tights',
      'has_stripes',
      'has_3d_pose',
      'thigh_pitch_deg',
      'crouch_ratio_3d',
      'scale_method',
      'confidence',
      'pose',
      'photo_licensed',
      'photo_license',
      'photo_source_url',
    ]
    const escape = (v: unknown) => `"${String(v ?? '').replace(/"/g, '""')}"`
    const lines = [
      headers.join(','),
      ...filtered.map((r) =>
        [
          r.season,
          r.start_year,
          r.player_name,
          r.team,
          r.pos ?? '',
          r.mp ?? '',
          r.height_display,
          r.height_in,
          r.outseam_in,
          r.outseam_cm,
          r.outseam_2d_raw_in,
          r.pose_correction_in,
          r.pct_height,
          r.hem_to_knee_in ?? '',
          r.sock_height_in ?? '',
          r.sock_height_cm ?? '',
          r.sock_pct_shin ?? '',
          r.sock_above_shoe_in ?? '',
          r.sock_tibia_pitch_deg ?? '',
          r.wearing_tights ?? '',
          r.has_stripes ?? '',
          r.has_3d_pose,
          r.thigh_pitch_deg ?? '',
          r.crouch_ratio_3d ?? '',
          r.scale_method,
          r.confidence,
          r.pose,
          r.photo_licensed,
          r.photo_licensed ? r.license ?? '' : '',
          r.photo_licensed ? r.source_url ?? '' : '',
        ]
          .map(escape)
          .join(','),
      ),
    ]
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'nba_shorts_and_socks_1946_2027_full.csv'
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="space-y-6">
      {/* Methodology Panel */}
      <section className="rounded-lg border border-line/90 bg-paper p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 text-stone text-xs font-mono-num uppercase tracking-widest">
              <Cpu className="h-4 w-4" />
              Local AI Computer-Vision Methodology · Orchestrated by Gemini Neon
            </div>
            <h2 className="mt-1 font-display text-2xl sm:text-3xl font-bold tracking-tight text-ink">
              How Each Shorts Length ({dataset.summary.total_observations.toLocaleString()}) &amp; Sock Height (
              {(dataset.sock_summary?.total_observations ?? 0).toLocaleString()}) Was Measured
            </h2>
            <p className="mt-1.5 max-w-3xl text-xs sm:text-sm leading-relaxed text-ink">
              Built end-to-end on Apple Silicon by{' '}
              <strong className="text-ink">Gemini Neon</strong> orchestrating six specialized local open-weight &amp;
              native vision models —{' '}
              <strong className="text-brass">Google SigLIP 2</strong>,{' '}
              <strong className="text-ocean">Meta SAM 3.1</strong>,{' '}
              <strong className="text-brass">Alibaba Qwen 4</strong>,{' '}
              <strong className="text-ocean">OpenMMLab RTMW3D-X</strong>,{' '}
              <strong className="text-ocean">USyd/JD ViTPose+ Huge</strong>, and{' '}
              <strong className="text-stone">Apple Vision 3D &amp; MLX</strong> — with zero cloud inference APIs.
            </p>
          </div>

          <div className="flex max-w-full flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setShowWriteup((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-2 text-xs font-semibold text-ink transition hover:border-brass/60 hover:text-brass"
            >
              <BookOpen className="h-3.5 w-3.5 text-brass" />
              {showWriteup ? 'Hide summary' : 'Show summary'}
              {showWriteup ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>
            <a
              href={GITHUB_WRITEUP_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-brass/40 bg-brass/15 px-3 py-2 text-xs font-semibold text-brass transition hover:bg-brass/25"
            >
              Full Writeup on GitHub
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3 text-sm text-ink">
          <div className="rounded-lg border border-line bg-surface p-4">
            <div className="font-mono-num text-xs font-semibold text-brass">
              01 · FULL CENSUS, GOOGLE SIGLIP 2 &amp; ALIBABA QWEN 4
            </div>
            <p className="mt-2 leading-relaxed text-ink/90">
              All 26,252 NBA/BAA player-seasons (5,480 players, 100% official Basketball-Reference heights) are matched
              to historical photographs, screened at ~82 img/s by local{' '}
              <code className="text-brass">Google SigLIP 2</code> (<code className="text-ink">so400m</code>),
              and audited in MLX batches by <code className="text-brass">Alibaba Qwen 4</code> (
              <code className="text-ink">35B-A3B-8bit</code>) to reject non-NBA uniforms, cropped ankles, calf
              sleeves, and same-color blended compression tights.
            </p>
          </div>
          <div className="rounded-lg border border-line bg-surface p-4">
            <div className="font-mono-num text-xs font-semibold text-ocean">
              02 · META SAM 3.1 &amp; MULTI-MODEL 3D POSE ENSEMBLE
            </div>
            <p className="mt-2 leading-relaxed text-ink/90">
              Vision-cached <code className="text-ocean">Meta SAM 3.1</code> (
              <code className="text-ink">Multiplex-BF16-MLX</code>) segments pixel masks for{' '}
              <code className="text-ocean">&quot;basketball shorts&quot;</code>,{' '}
              <code className="text-ocean">&quot;sock&quot;</code>, and{' '}
              <code className="text-ocean">&quot;shoe&quot;</code> (with Voronoi two-leg separation and ankle
              anchoring), while <code className="text-ocean">USyd/JD ViTPose+ Huge</code> +{' '}
              <code className="text-ocean">OpenMMLab RTMW3D-X</code> +{' '}
              <code className="text-ocean">Apple Vision 3D</code> extract sub-pixel joints, thigh pitch, tibia pitch,
              and crouch compression.
            </p>
          </div>
          <div className="rounded-lg border border-line bg-surface p-4">
            <div className="font-mono-num text-xs font-semibold text-stone">
              03 · 3D POSE UN-WARP &amp; RIGID TIBIA SCALING
            </div>
            <p className="mt-2 leading-relaxed text-ink/90">
              Shorts outseams are calibrated to official height on <code className="text-stone">Apple MLX</code>{' '}
              with raised-arms guards, occluded-thigh filtering, 3D crouch un-compression, and thigh-pitch correction.
              Sock heights blend the pitch-invariant rigid shin ratio (
              <code className="text-stone">% shin × 0.246 H</code>) with 3D tibia-pitch un-foreshortening at 100%
              3D lock, holding cross-pose bias within <code className="text-stone">±0.10&quot;</code> across all 4
              poses.
            </p>
          </div>
        </div>

        {/* Open-License Photo Transparency Note */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-stone/25 bg-stone/20 px-4 py-3 text-xs text-ink">
          <div className="flex items-start gap-2.5">
            <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-stone" />
            <p className="leading-relaxed">
              <strong className="text-stone">Strict Open-License Photo Display:</strong> All{' '}
              <strong className="text-ink">{dataset.summary.total_observations.toLocaleString()} shorts</strong> and{' '}
              <strong className="text-ocean">
                {(dataset.sock_summary?.total_observations ?? 0).toLocaleString()} sock
              </strong>{' '}
              numeric measurements across all 81 NBA seasons are preserved in every chart, trendline, and CSV export.
              Displayed photographs are strictly limited to{' '}
              <strong className="text-stone">{licensedCount.toLocaleString()} open-licensed</strong> Wikimedia
              Commons &amp; Flickr Creative Commons / Public Domain images; all editorial, All Rights Reserved, and
              NC/ND photographs were measured offline and omitted from public hosting.
            </p>
          </div>
        </div>

        {/* Expandable Full Writeup Summary */}
        {showWriteup && (
          <div className="mt-4 rounded-lg border border-line/80 bg-surface p-5 space-y-4 text-sm leading-relaxed text-ink">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3">
              <h3 className="font-display text-xl font-bold tracking-tight text-ink">
                NBA Shorts &amp; Socks methodology
              </h3>
              <a
                href={GITHUB_REPO_URL}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 font-mono-num text-xs text-brass hover:underline"
              >
                github.com/toddsherman/nba-shorts-and-socks <ExternalLink className="h-3 w-3" />
              </a>
            </div>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="space-y-2.5">
                <h4 className="font-mono-num text-xs font-semibold uppercase tracking-wider text-brass">
                  1. The Great Inverse Mirror (r = −0.93)
                </h4>
                <p>
                  Across all 81 NBA seasons (3,698 shorts and 2,428 sock measurements spanning 1,534 unique players),
                  basketball shorts and socks move in near-exact opposition from 1965 onward (
                  <strong className="text-ink">r = −0.90 raw</strong>,{' '}
                  <strong className="text-ocean">r = −0.93 smoothed</strong>). When shorts hit their all-time low in
                  the mid-1970s (<strong className="text-brass">10.7&quot; trend</strong> in 1974–75), striped tube
                  socks surged over halfway up the shin (<strong className="text-ocean">10.8&quot; trend</strong> in
                  1978–79, 72% striped).
                </p>
                <p>
                  Through the Jordan, Fab Five, and Allen Iverson era, shorts stretched nearly{' '}
                  <strong className="text-brass">+7.8&quot;</strong> past the knee (
                  <strong className="text-ink">18.5&quot; trend</strong> in 2004–05), while socks simultaneously fell{' '}
                  <strong className="text-ocean">−6.9&quot;</strong> down to ankle cuts (
                  <strong className="text-ink">3.9&quot; trend</strong> in 1998–99). Remarkably, total leg fabric
                  (shorts outseam + sock height) stayed tightly conserved around <strong className="text-ink">~21.5–22.5&quot;</strong>{' '}
                  across six decades.
                </p>
              </div>
              <div className="space-y-2.5">
                <h4 className="font-mono-num text-xs font-semibold uppercase tracking-wider text-ocean">
                  2. The Modern Reversal &amp; Compression Tights
                </h4>
                <p>
                  After peaking in the mid-2000s, modern NBA shorts retracted nearly{' '}
                  <strong className="text-stone">−2.0&quot;</strong> back above the knee (
                  <strong className="text-ink">16.6&quot;</strong> in 2026–27), while padded Stance and Nike Elite
                  crew socks climbed back up <strong className="text-ocean">+1.4&quot;</strong> to mid-calf (
                  <strong className="text-ink">5.3&quot;</strong>) alongside full-length compression tights worn by
                  nearly half (<strong className="text-signal">48.5%</strong>) of players in the 2020s.
                </p>
                <h4 className="pt-1 font-mono-num text-xs font-semibold uppercase tracking-wider text-stone">
                  3. Orchestrated Local AI Pipeline
                </h4>
                <p>
                  Every step — census ingestion, zero-shot filtering (<strong className="text-ink">Google SigLIP 2</strong>
                  ), uniform/occlusion auditing (<strong className="text-ink">Alibaba Qwen 4</strong>), garment pixel
                  masking (<strong className="text-ink">Meta SAM 3.1</strong>), and 3D pose un-foreshortening (
                  <strong className="text-ink">USyd/JD ViTPose+ Huge</strong>,{' '}
                  <strong className="text-ink">OpenMMLab RTMW3D-X</strong>, and{' '}
                  <strong className="text-ink">Apple Vision 3D &amp; MLX</strong>) — was designed, debugged, and
                  audited locally on Apple Silicon by <strong className="text-ink">Gemini Neon</strong>.
                </p>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Searchable Full Data Table */}
      <section className="rounded-lg border border-line/90 bg-paper p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-ocean text-xs font-mono-num uppercase tracking-widest">
              <Table className="h-4 w-4" />
              Complete Measurement Ledger
            </div>
            <h2 className="mt-1 font-display text-2xl font-bold tracking-tight text-ink">
              All {allRows.length.toLocaleString()} Verified Player-Season Measurements
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-muted" />
              <input
                type="text"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value)
                  setPage(0)
                }}
                placeholder="Filter player, year, team..."
                className="w-52 rounded-lg border border-line bg-surface py-1.5 pl-8 pr-3 text-xs text-ink placeholder:text-muted focus:border-brass focus:outline-none"
              />
            </div>

            <button
              type="button"
              onClick={() => {
                setSockOnly((v) => !v)
                setPage(0)
              }}
              className={`rounded-lg border px-2.5 py-1.5 font-mono-num text-xs transition ${
                sockOnly
                  ? 'border-ocean/60 bg-ocean/15 text-ocean'
                  : 'border-line bg-surface text-ink hover:border-muted'
              }`}
            >
              Has Sock Data
            </button>

            <button
              type="button"
              onClick={() => {
                setLicensedOnly((v) => !v)
                setPage(0)
              }}
              className={`rounded-lg border px-2.5 py-1.5 font-mono-num text-xs transition ${
                licensedOnly
                  ? 'border-stone/60 bg-stone/15 text-stone'
                  : 'border-line bg-surface text-ink hover:border-muted'
              }`}
            >
              CC/PD Photo ({licensedCount.toLocaleString()})
            </button>

            <select
              value={posFilter}
              onChange={(e) => {
                setPosFilter(e.target.value)
                setPage(0)
              }}
              aria-label="Filter ledger by position"
              className="rounded-lg border border-line bg-surface px-2.5 py-1.5 font-mono-num text-xs text-ink focus:border-brass focus:outline-none"
            >
              <option value="all">All Pos</option>
              {['PG', 'SG', 'SF', 'PF', 'C'].map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>

            <select
              value={decade}
              onChange={(e) => {
                setDecade(e.target.value)
                setPage(0)
              }}
              aria-label="Filter ledger by decade"
              className="rounded-lg border border-line bg-surface px-2.5 py-1.5 font-mono-num text-xs text-ink focus:border-brass focus:outline-none"
            >
              <option value="all">All Decades</option>
              {[1940, 1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020].map((d) => (
                <option key={d} value={d}>
                  {d}s
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={exportCsv}
              className="inline-flex items-center gap-1.5 rounded-lg border border-brass/40 bg-brass/15 px-3 py-1.5 text-xs font-medium text-brass transition hover:bg-brass/25"
            >
              <Download className="h-3.5 w-3.5" />
              Export CSV ({filtered.length.toLocaleString()})
            </button>
          </div>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-line text-[11px] font-mono-num uppercase tracking-wider text-muted">
                <th className="py-2.5 pr-3">Season</th>
                <th className="py-2.5 pr-3">Player</th>
                <th className="py-2.5 pr-3">Pos</th>
                <th className="py-2.5 pr-3">Height</th>
                <th className="py-2.5 pr-3">Shorts</th>
                <th className="py-2.5 pr-3">Sock Height</th>
                <th className="py-2.5 pr-3">% Shin</th>
                <th className="py-2.5 pr-3">Pose / 3D Pitch</th>
                <th className="py-2.5 pr-3">Details</th>
                <th className="py-2.5 pr-3">Photo</th>
                <th className="py-2.5">Conf.</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/70">
              {visible.map((r) => (
                <tr
                  key={r.id}
                  onClick={() => onJumpToSeason(r.season)}
                  className="cursor-pointer transition hover:bg-line/40"
                >
                  <td className="py-2 pr-3 font-mono-num font-semibold text-brass">{r.season}</td>
                  <td className="py-2 pr-3 font-medium text-ink">
                    {r.player_name}
                    {r.team && <span className="ml-1.5 text-muted">{r.team}</span>}
                  </td>
                  <td className="py-2 pr-3 font-mono-num text-ocean/90">{r.pos || '—'}</td>
                  <td className="py-2 pr-3 font-mono-num text-ink">{r.height_display}</td>
                  <td className="py-2 pr-3 font-mono-num font-semibold text-ink">
                    {unit === 'in' ? `${r.outseam_in.toFixed(1)}"` : `${r.outseam_cm.toFixed(1)} cm`}
                  </td>
                  <td className="py-2 pr-3 font-mono-num font-semibold text-ocean">
                    {r.sock_height_in !== null && r.sock_height_in !== undefined
                      ? unit === 'in'
                        ? `${r.sock_height_in.toFixed(1)}"`
                        : `${(r.sock_height_cm ?? r.sock_height_in * 2.54).toFixed(1)} cm`
                      : '—'}
                  </td>
                  <td className="py-2 pr-3 font-mono-num text-ink">
                    {r.sock_pct_shin !== null && r.sock_pct_shin !== undefined ? `${r.sock_pct_shin.toFixed(0)}%` : '—'}
                  </td>
                  <td className="py-2 pr-3 font-mono-num text-ink">
                    <span className="capitalize">{r.pose.replace(/_/g, ' ').split(' ')[0]}</span>
                    {r.thigh_pitch_deg !== null ? <span className="ml-1 text-ocean">{r.thigh_pitch_deg.toFixed(0)}°</span> : null}
                  </td>
                  <td className="py-2 pr-3 font-mono-num text-[10.5px] text-muted">
                    <div className="flex items-center gap-1">
                      {r.has_stripes && <span className="rounded bg-brass/15 px-1.5 py-0.5 text-brass">Striped</span>}
                      {r.wearing_tights && <span className="rounded bg-signal/20 px-1.5 py-0.5 text-signal">Tights</span>}
                      {!r.has_stripes && !r.wearing_tights && <span>—</span>}
                    </div>
                  </td>
                  <td className="py-2 pr-3 font-mono-num text-[10px]">
                    {r.photo_licensed ? (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation()
                          if (onInspectPlayer) {
                            onInspectPlayer(r.season, r.id)
                          } else {
                            onJumpToSeason(r.season)
                          }
                        }}
                        title={`Inspect licensed photo (${r.license || 'CC/PD'})`}
                        className="inline-flex items-center gap-1 rounded border border-stone/35 bg-stone/10 px-2 py-0.5 text-stone transition hover:border-stone/70 hover:bg-stone/20"
                      >
                        <Camera className="h-3 w-3" />
                        <span>{formatLicenseBadge(r.license)}</span>
                      </button>
                    ) : (
                      <span className="inline-flex items-center rounded border border-line bg-surface/70 px-1.5 py-0.5 text-muted">
                        Measured offline
                      </span>
                    )}
                  </td>
                  <td className="py-2">
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono-num text-[10px] uppercase ${
                        r.confidence === 'high'
                          ? 'bg-stone/20 text-stone'
                          : r.confidence === 'medium'
                            ? 'bg-brass/20 text-brass'
                            : 'bg-line/60 text-ink'
                      }`}
                    >
                      {r.confidence}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="mt-4 flex items-center justify-between text-xs text-muted font-mono-num">
          <span>
            Showing {filtered.length === 0 ? 0 : page * pageSize + 1}–{Math.min(filtered.length, (page + 1) * pageSize)} of{' '}
            {filtered.length.toLocaleString()} matching records
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={page === 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
              className="rounded border border-line bg-surface px-2.5 py-1 disabled:opacity-40 hover:border-brass"
            >
              Prev
            </button>
            <span>
              {page + 1} / {totalPages}
            </span>
            <button
              type="button"
              disabled={page + 1 >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
              className="rounded border border-line bg-surface px-2.5 py-1 disabled:opacity-40 hover:border-brass"
            >
              Next
            </button>
          </div>
        </div>
      </section>
    </div>
  )
}
