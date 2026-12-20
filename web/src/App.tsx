import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Layers,
  Pause,
  Play,
  Ruler,
  Scan,
  Search,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  Users,
  X,
} from 'lucide-react'
import type { DatasetPayload, PlayerObservation, SeasonDetailPayload, StudyMode } from './types'
import {
  ShortsTrendChart,
  type ChartMetric,
  type ColorMode,
  type PoseFilter,
  type SockChartMetric,
} from './components/ShortsTrendChart'
import { ShortsSilhouette } from './components/ShortsSilhouette'
import { PlayerOverlaySvg, PlayerPhotoCard } from './components/PlayerPhotoCard'
import { PoseAnalysisPanel } from './components/PoseAnalysisPanel'
import { PositionAndHeightPanel } from './components/PositionAndHeightPanel'
import { EraCompare } from './components/EraCompare'
import { DataExplorer } from './components/DataExplorer'
import { formatLicenseBadge, getPhotoSrc, sourcePlatformName } from './utils/license'

const GITHUB_REPO_URL = 'https://github.com/toddsherman/nba-shorts-and-socks'
const GITHUB_WRITEUP_URL = 'https://github.com/toddsherman/nba-shorts-and-socks/blob/main/WRITEUP.md'
const DATA_BASE = `${import.meta.env.BASE_URL}data`

type GalleryTab = 'all' | 'has_sock' | 'grouped' | 'standing_upright' | 'dribbling_crouching' | 'jumping_shooting' | 'multi'
type CohortSort = 'mp' | 'longest' | 'shortest' | 'tallest_sock' | 'shortest_sock' | 'tallest'

export default function App() {
  const [dataset, setDataset] = useState<DatasetPayload | null>(null)
  const [error, setError] = useState<string | null>(null)

  const [studyMode, setStudyMode] = useState<StudyMode>('both')
  const [selectedIdx, setSelectedIdx] = useState<number>(0)
  const [isPlaying, setIsPlaying] = useState<boolean>(false)
  const [playSpeedMs, setPlaySpeedMs] = useState<number>(420)
  const [unit, setUnit] = useState<'in' | 'cm'>('in')
  const [metric, setMetric] = useState<ChartMetric>('outseam')
  const [sockMetric, setSockMetric] = useState<SockChartMetric>('sock_height')
  const [showPlayersScatter, setShowPlayersScatter] = useState<boolean>(true)
  const [showBands, setShowBands] = useState<boolean>(true)
  const [colorMode, setColorMode] = useState<ColorMode>('standard')
  const [showRaw2D, setShowRaw2D] = useState<boolean>(false)
  const [poseFilter, setPoseFilter] = useState<PoseFilter>('all')
  const [chartPosFilter, setChartPosFilter] = useState<string>('all')

  const [showCvOverlays, setShowCvOverlays] = useState<boolean>(true)
  const [galleryTab, setGalleryTab] = useState<GalleryTab>('all')
  const [cohortPosFilter, setCohortPosFilter] = useState<string>('all')
  const [cohortSearch, setCohortSearch] = useState<string>('')
  const [cohortSort, setCohortSort] = useState<CohortSort>('mp')
  const [visibleLimit, setVisibleLimit] = useState<number>(25)
  const [focusedPlayerId, setFocusedPlayerId] = useState<string | null>(null)
  const [modalPlayer, setModalPlayer] = useState<PlayerObservation | null>(null)

  const seasonCacheRef = useRef<Map<string, PlayerObservation[]>>(new Map())
  const [seasonPlayers, setSeasonPlayers] = useState<PlayerObservation[]>([])
  const [loadingSeason, setLoadingSeason] = useState<boolean>(false)

  const [compareLeft, setCompareLeft] = useState<number>(29) // 1975-76 Tube Socks Peak
  const [compareRight, setCompareRight] = useState<number>(59) // 2005-06 Peak Baggy / Low Socks

  useEffect(() => {
    fetch(`${DATA_BASE}/nba_shorts_dataset.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`Failed to load dataset (${r.status})`)
        return r.json()
      })
      .then((d: DatasetPayload) => {
        setDataset(d)
        // Start on iconic 1975-76 (8 licensed CC/PD photos with both shorts + socks)
        const idx75 = d.seasons.findIndex((s) => s.start_year === 1975)
        setSelectedIdx(idx75 >= 0 ? idx75 : 0)
        const idxMin = d.seasons.findIndex((s) => s.season === d.summary.shortest_season.season)
        const idxMax = d.seasons.findIndex((s) => s.season === d.summary.longest_season.season)
        if (idxMin >= 0) setCompareLeft(idxMin)
        if (idxMax >= 0) setCompareRight(idxMax)
      })
      .catch((e) => setError(String(e)))
  }, [])

  // Sync default gallery tab gently when switching between Shorts & Socks modes
  const handleStudyModeChange = (next: StudyMode) => {
    setStudyMode(next)
    if (next === 'socks' && galleryTab === 'all') {
      setGalleryTab('has_sock')
    } else if (next !== 'socks' && galleryTab === 'has_sock') {
      setGalleryTab('all')
    }
  }

  const handleInspectLedgerPlayer = async (seasonStr: string, obsId: string) => {
    if (!dataset) return
    let plist = seasonCacheRef.current.get(seasonStr)
    if (!plist) {
      try {
        const res = await fetch(`${DATA_BASE}/seasons/${seasonStr}.json`)
        if (res.ok) {
          const detail: SeasonDetailPayload = await res.json()
          plist = detail.players ?? []
          seasonCacheRef.current.set(seasonStr, plist)
        }
      } catch {
        return
      }
    }
    const target = plist?.find((p) => p.id === obsId)
    if (target && target.photo_licensed && getPhotoSrc(target)) {
      setModalPlayer(target)
    }
  }

  // Load selected season's full player detail + prefetch neighbors
  useEffect(() => {
    if (!dataset) return
    const s = dataset.seasons[selectedIdx]
    if (!s) return

    setFocusedPlayerId(null)
    setVisibleLimit(25)

    if (s.players && s.players.length > 0) {
      setSeasonPlayers(s.players)
      setLoadingSeason(false)
      return
    }

    const cached = seasonCacheRef.current.get(s.season)
    if (cached) {
      setSeasonPlayers(cached)
      setLoadingSeason(false)
    } else {
      setLoadingSeason(true)
      let cancelled = false
      fetch(`${DATA_BASE}/seasons/${s.season}.json`)
        .then((r) => (r.ok ? r.json() : null))
        .then((detail: SeasonDetailPayload | null) => {
          if (cancelled) return
          const plist = detail?.players ?? []
          seasonCacheRef.current.set(s.season, plist)
          setSeasonPlayers(plist)
          setLoadingSeason(false)
        })
        .catch(() => {
          if (!cancelled) setLoadingSeason(false)
        })
      return () => {
        cancelled = true
      }
    }

    for (const delta of [-1, 1]) {
      const nb = dataset.seasons[selectedIdx + delta]
      if (nb && !nb.players && !seasonCacheRef.current.has(nb.season)) {
        fetch(`${DATA_BASE}/seasons/${nb.season}.json`)
          .then((r) => (r.ok ? r.json() : null))
          .then((detail: SeasonDetailPayload | null) => {
            if (detail?.players) seasonCacheRef.current.set(nb.season, detail.players)
          })
          .catch(() => {})
      }
    }
  }, [dataset, selectedIdx])

  useEffect(() => {
    if (!isPlaying || !dataset) return
    const timer = window.setInterval(() => {
      setSelectedIdx((prev) => {
        if (prev >= dataset.seasons.length - 1) {
          setIsPlaying(false)
          return prev
        }
        return prev + 1
      })
    }, playSpeedMs)
    return () => window.clearInterval(timer)
  }, [isPlaying, playSpeedMs, dataset])

  useEffect(() => {
    if (!dataset) return
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return
      if (e.key === 'ArrowRight') {
        setIsPlaying(false)
        setSelectedIdx((i) => Math.min(dataset.seasons.length - 1, i + 1))
      } else if (e.key === 'ArrowLeft') {
        setIsPlaying(false)
        setSelectedIdx((i) => Math.max(0, i - 1))
      } else if (e.key === ' ' && !modalPlayer) {
        e.preventDefault()
        setIsPlaying((p) => !p)
      } else if (e.key === 'Escape' && modalPlayer) {
        setModalPlayer(null)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [dataset, modalPlayer])

  const currentSeason = dataset?.seasons[selectedIdx] ?? null
  const activeEras = studyMode === 'socks' && dataset?.sock_eras ? dataset.sock_eras : dataset?.eras ?? []
  const activeMilestones =
    studyMode === 'socks' && dataset?.sock_milestones ? dataset.sock_milestones : dataset?.milestones ?? []

  const currentEra = useMemo(() => {
    if (!dataset || !currentSeason) return null
    if (studyMode === 'socks' && dataset.sock_eras) {
      return dataset.sock_eras.find((e) => e.id === currentSeason.sock_era_id) ?? dataset.sock_eras[0]
    }
    return dataset.eras.find((e) => e.id === currentSeason.era_id) ?? dataset.eras[0]
  }, [dataset, currentSeason, studyMode])

  const focusedPlayer = useMemo(
    () => seasonPlayers.find((p) => p.id === focusedPlayerId) ?? null,
    [seasonPlayers, focusedPlayerId],
  )

  const licensedSeasonPlayers = useMemo(
    () => seasonPlayers.filter((p) => p.photo_licensed && Boolean(getPhotoSrc(p))),
    [seasonPlayers],
  )

  const filterAndSortPlayers = (sourceList: PlayerObservation[]) => {
    const q = cohortSearch.trim().toLowerCase()
    const list = sourceList.filter((p) => {
      if (cohortPosFilter !== 'all' && (p.pos || '') !== cohortPosFilter) return false
      if (q && !p.player_name.toLowerCase().includes(q) && !(p.team || '').toLowerCase().includes(q)) return false
      return true
    })
    const copy = [...list]
    if (cohortSort === 'longest') copy.sort((a, b) => b.outseam_in - a.outseam_in)
    else if (cohortSort === 'shortest') copy.sort((a, b) => a.outseam_in - b.outseam_in)
    else if (cohortSort === 'tallest_sock')
      copy.sort((a, b) => (b.sock?.sock_height_in ?? -1) - (a.sock?.sock_height_in ?? -1))
    else if (cohortSort === 'shortest_sock')
      copy.sort((a, b) => (a.sock?.sock_height_in ?? 999) - (b.sock?.sock_height_in ?? 999))
    else if (cohortSort === 'tallest') copy.sort((a, b) => b.height_in - a.height_in)
    else copy.sort((a, b) => (b.mp ?? 0) - (a.mp ?? 0))
    return copy
  }

  const filteredSeasonPlayers = useMemo(
    () => filterAndSortPlayers(licensedSeasonPlayers),
    [licensedSeasonPlayers, cohortPosFilter, cohortSearch, cohortSort],
  )

  const filteredAllMeasuredPlayers = useMemo(
    () => filterAndSortPlayers(seasonPlayers),
    [seasonPlayers, cohortPosFilter, cohortSearch, cohortSort],
  )

  const groupedPlayers = useMemo(() => {
    const map = new Map<string, PlayerObservation[]>()
    for (const p of filteredSeasonPlayers) {
      const arr = map.get(p.player_name) ?? []
      arr.push(p)
      map.set(p.player_name, arr)
    }
    return Array.from(map.entries()).map(([name, samples]) => ({
      name,
      samples,
      meanIn: samples.reduce((a, b) => a + b.outseam_in, 0) / samples.length,
    }))
  }, [filteredSeasonPlayers])

  const sockCountInSeason = useMemo(() => filteredSeasonPlayers.filter((p) => Boolean(p.sock)).length, [filteredSeasonPlayers])

  const visibleCards = useMemo(() => {
    if (galleryTab === 'all') return filteredSeasonPlayers
    if (galleryTab === 'has_sock') return filteredSeasonPlayers.filter((p) => Boolean(p.sock))
    if (galleryTab === 'multi') {
      const multiNames = new Set(groupedPlayers.filter((g) => g.samples.length >= 2).map((g) => g.name))
      return filteredSeasonPlayers.filter((p) => multiNames.has(p.player_name))
    }
    if (galleryTab === 'standing_upright' || galleryTab === 'dribbling_crouching' || galleryTab === 'jumping_shooting') {
      return filteredSeasonPlayers.filter((p) => p.pose === galleryTab)
    }
    return filteredSeasonPlayers
  }, [filteredSeasonPlayers, galleryTab, groupedPlayers])

  if (error) {
    return (
      <div className="flex min-h-screen items-center justify-center p-8 text-center">
        <div className="max-w-md rounded-xl border border-red-500/40 bg-red-950/30 p-6">
          <h1 className="font-display text-2xl font-bold text-red-300">Dataset Not Loaded</h1>
          <p className="mt-2 text-sm text-slate-300">{error}</p>
        </div>
      </div>
    )
  }

  if (!dataset || !currentSeason) {
    return (
      <div className="flex min-h-screen items-center justify-center text-slate-400 font-mono-num text-sm">
        Loading 81 years of NBA Shorts &amp; Socks measurements...
      </div>
    )
  }

  const {
    summary,
    sock_summary,
    pose_analysis,
    sock_pose_analysis,
    position_analysis,
    sock_position_analysis,
    height_analysis,
    sock_height_analysis,
    eras,
    seasons,
  } = dataset
  const fmtLen = (inches: number) => (unit === 'in' ? `${inches.toFixed(1)}"` : `${(inches * 2.54).toFixed(1)} cm`)
  const decadeJumps = [1946, 1955, 1965, 1975, 1985, 1995, 2005, 2015, 2025]

  const silhouetteOutseam = focusedPlayer ? focusedPlayer.outseam_in : currentSeason.mean_in
  const silhouetteSock = focusedPlayer ? (focusedPlayer.sock?.sock_height_in ?? null) : (currentSeason.sock?.mean_in ?? null)
  const silhouetteSockStriped = focusedPlayer
    ? Boolean(focusedPlayer.sock?.has_stripes)
    : (currentSeason.sock?.stripes_pct ?? 0) >= 30
  const silhouetteHeight = focusedPlayer ? focusedPlayer.height_in : 78
  const silhouetteLabel = focusedPlayer
    ? `${focusedPlayer.player_name} (${focusedPlayer.height_display})`
    : `${currentSeason.season} Mean (${currentSeason.n_unique_players} players)`

  const ciHalfIn = (currentSeason.ci95_high_in - currentSeason.ci95_low_in) / 2
  const sockCiHalfIn = currentSeason.sock ? (currentSeason.sock.ci95_high_in - currentSeason.sock.ci95_low_in) / 2 : 0

  const activePosAnalysis = studyMode === 'socks' && sock_position_analysis ? sock_position_analysis : position_analysis
  const activeHtAnalysis = studyMode === 'socks' && sock_height_analysis ? sock_height_analysis : height_analysis
  const activePoseAnalysis = studyMode === 'socks' && sock_pose_analysis ? sock_pose_analysis : pose_analysis
  const panelGarmentMode: 'shorts' | 'socks' = studyMode === 'socks' ? 'socks' : 'shorts'

  const showBandsButton =
    studyMode === 'both' || (studyMode === 'shorts' && metric === 'outseam') || (studyMode === 'socks' && sockMetric === 'sock_height')

  return (
    <div className="min-h-screen bg-[#0e1116] text-[#f3efe6]">
      {/* Shared 40px sticky todd.sh return bar */}
      <nav className="todd-return-bar" aria-label="Site navigation">
        <a href="https://www.todd.sh">← todd.sh</a>
        <a href={GITHUB_REPO_URL} target="_blank" rel="noreferrer">
          GitHub ↗
        </a>
      </nav>

      <div
        className={`pointer-events-none fixed inset-x-0 top-10 h-96 ${
          studyMode === 'socks'
            ? 'bg-[radial-gradient(ellipse_at_top,rgba(34,211,238,0.12),transparent_68%)]'
            : 'bg-[radial-gradient(ellipse_at_top,rgba(245,158,11,0.11),transparent_68%)]'
        }`}
      />

      <div className="relative mx-auto max-w-[1380px] px-4 py-7 sm:px-6 lg:px-8 space-y-7">
        {/* ================= HERO HEADER ================= */}
        <header className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between border-b border-slate-800/90 pb-6">
          <div className="max-w-3xl">
            <div
              className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 font-mono-num text-[11px] uppercase tracking-widest ${
                studyMode === 'socks'
                  ? 'border-cyan-500/35 bg-cyan-500/10 text-cyan-300'
                  : 'border-amber-500/35 bg-amber-500/10 text-amber-300'
              }`}
            >
              <Scan className="h-3.5 w-3.5" />
              1946–47 to 2026–27 · Full-League Scale · 3D Pose-Corrected CV Study
            </div>
            <h1 className="mt-3 font-display text-4xl sm:text-6xl font-extrabold uppercase leading-[0.95] tracking-tight text-white">
              {studyMode === 'socks' ? (
                <>
                  The Rise, Drop &amp; Revival of <span className="text-cyan-400">NBA Socks</span>
                </>
              ) : studyMode === 'both' ? (
                <>
                  81 Years of <span className="text-amber-400">NBA Shorts</span> vs. <span className="text-cyan-400">Socks</span>
                </>
              ) : (
                <>
                  The Rise &amp; Retraction of <span className="text-amber-400">NBA Shorts</span>
                </>
              )}
            </h1>
            <p className="mt-3 text-sm sm:text-base leading-relaxed text-slate-300">
              {studyMode === 'socks' && sock_summary ? (
                <>
                  Derived 3D tibia-corrected sock heights above the ankle across all{' '}
                  <strong className="text-white">{sock_summary.total_seasons} NBA seasons</strong> from{' '}
                  <strong className="text-white">{sock_summary.total_observations.toLocaleString()} verified lower-leg photographs</strong>{' '}
                  covering <strong className="text-cyan-300">{sock_summary.unique_players.toLocaleString()} unique NBA players</strong>{' '}
                  (avg {sock_summary.avg_per_season}/season) — revealing an almost exact inverse mirror against shorts length since 1965 (
                  <strong className="text-cyan-300">r = {sock_summary.shorts_socks_trend_r_since_1965.toFixed(2)}</strong>).
                </>
              ) : studyMode === 'both' && sock_summary ? (
                <>
                  Comparing <strong className="text-amber-300">{summary.total_observations.toLocaleString()} shorts outseams</strong> and{' '}
                  <strong className="text-cyan-300">{sock_summary.total_observations.toLocaleString()} sock heights</strong> across the exact
                  same 81-season NBA archive ({summary.unique_players.toLocaleString()} players): as shorts dropped toward the knee, socks retreated
                  to the ankle (<strong className="text-white">r = {sock_summary.shorts_socks_r_since_1965.toFixed(2)}</strong> raw ·{' '}
                  <strong className="text-cyan-300">{sock_summary.shorts_socks_trend_r_since_1965.toFixed(2)}</strong> smoothed since 1965).
                </>
              ) : (
                <>
                  Derived 3D pose-corrected outseam lengths across all <strong className="text-white">{summary.total_seasons} NBA seasons</strong> from{' '}
                  <strong className="text-white">{summary.total_observations.toLocaleString()} verified photographs</strong> covering{' '}
                  <strong className="text-amber-300">{summary.unique_players.toLocaleString()} unique NBA players</strong>
                  {summary.total_census_unique_players
                    ? ` (${Math.round((100 * summary.unique_players) / summary.total_census_unique_players)}% of all ${summary.total_census_unique_players.toLocaleString()} players in NBA history · avg ${summary.avg_per_season}/season)`
                    : ` (avg ${summary.avg_per_season}/season)`}
                  , compensating every measurement for 3D thigh pitch, knee bend, and crouch compression.
                </>
              )}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 self-start lg:self-end">
            {/* Global Study Mode Switcher */}
            {sock_summary && (
              <div className="inline-flex rounded-lg border border-slate-700/90 bg-[#141923] p-1 font-mono-num text-xs">
                <button
                  type="button"
                  onClick={() => handleStudyModeChange('shorts')}
                  className={`rounded-md px-3 py-1.5 font-semibold transition ${
                    studyMode === 'shorts' ? 'bg-amber-400 text-[#0e1116]' : 'text-slate-300 hover:text-white'
                  }`}
                >
                  Shorts
                </button>
                <button
                  type="button"
                  onClick={() => handleStudyModeChange('socks')}
                  className={`rounded-md px-3 py-1.5 font-semibold transition ${
                    studyMode === 'socks' ? 'bg-cyan-400 text-[#0e1116]' : 'text-slate-300 hover:text-white'
                  }`}
                >
                  Sock Height
                </button>
                <button
                  type="button"
                  onClick={() => handleStudyModeChange('both')}
                  className={`rounded-md px-3 py-1.5 font-semibold transition ${
                    studyMode === 'both'
                      ? 'bg-gradient-to-r from-amber-400 to-cyan-400 text-[#0e1116]'
                      : 'text-slate-300 hover:text-white'
                  }`}
                >
                  Shorts vs. Socks
                </button>
              </div>
            )}

            <div className="inline-flex rounded-lg border border-slate-700/90 bg-[#141923] p-1 font-mono-num text-xs">
              <button
                type="button"
                onClick={() => setUnit('in')}
                className={`rounded-md px-2.5 py-1.5 font-semibold transition ${
                  unit === 'in' ? 'bg-slate-200 text-[#0e1116]' : 'text-slate-300 hover:text-white'
                }`}
              >
                in
              </button>
              <button
                type="button"
                onClick={() => setUnit('cm')}
                className={`rounded-md px-2.5 py-1.5 font-semibold transition ${
                  unit === 'cm' ? 'bg-slate-200 text-[#0e1116]' : 'text-slate-300 hover:text-white'
                }`}
              >
                cm
              </button>
            </div>
          </div>
        </header>

        {/* ================= KEY FINDINGS KPI STRIP ================= */}
        {studyMode === 'socks' && sock_summary ? (
          <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-[#131822] p-4">
              <div className="font-mono-num text-[11px] uppercase tracking-wider text-cyan-400">Tube-Sock Peak Trend</div>
              <div className="mt-1 font-mono-num text-2xl sm:text-3xl font-bold text-white">
                {fmtLen(sock_summary.peak_season.trend_in)}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                Peak in <span className="text-slate-200 font-medium">{sock_summary.peak_season.season}</span> ·{' '}
                {sock_summary.stripes_pct_1970s.toFixed(0)}% striped (1970s)
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#131822] p-4">
              <div className="font-mono-num text-[11px] uppercase tracking-wider text-amber-400">Low-Ankle Trough</div>
              <div className="mt-1 font-mono-num text-2xl sm:text-3xl font-bold text-white">
                {fmtLen(sock_summary.lowest_season.trend_in)}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                Low in <span className="text-slate-200 font-medium">{sock_summary.lowest_season.season}</span> (−
                {fmtLen(sock_summary.peak_drop_in)} from peak)
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#131822] p-4">
              <div className="font-mono-num text-[11px] uppercase tracking-wider text-violet-400">Current 2026–27</div>
              <div className="mt-1 font-mono-num text-2xl sm:text-3xl font-bold text-white">
                {fmtLen(sock_summary.latest_season.trend_in)}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                +{fmtLen(sock_summary.modern_rebound_in)} rebound · {sock_summary.tights_pct_2020s.toFixed(0)}% tights (2020s)
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#131822] p-4">
              <div className="font-mono-num text-[11px] uppercase tracking-wider text-emerald-400">Sock Scale &amp; 3D Tibia</div>
              <div className="mt-1 font-mono-num text-2xl sm:text-3xl font-bold text-white">
                {sock_summary.total_observations.toLocaleString()}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                {sock_summary.unique_players.toLocaleString()} players · {sock_summary.avg_per_season}/yr ·{' '}
                {(sock_pose_analysis?.pct_with_3d_pose ?? 72).toFixed(0)}% 3D shin
              </div>
            </div>
          </section>
        ) : studyMode === 'both' && sock_summary ? (
          <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-[#131822] p-4">
              <div className="font-mono-num text-[11px] uppercase tracking-wider text-cyan-400">Inverse Mirror (1965–2026)</div>
              <div className="mt-1 font-mono-num text-2xl sm:text-3xl font-bold text-cyan-300">
                r = {sock_summary.shorts_socks_trend_r_since_1965.toFixed(2)}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                Raw season means: r = {sock_summary.shorts_socks_r_since_1965.toFixed(2)} (all 81 yrs: {sock_summary.shorts_socks_r_all.toFixed(2)})
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#131822] p-4">
              <div className="font-mono-num text-[11px] uppercase tracking-wider text-amber-400">Shorts Swing</div>
              <div className="mt-1 font-mono-num text-2xl sm:text-3xl font-bold text-white">
                {fmtLen(summary.shortest_season.trend_in)} → {fmtLen(summary.longest_season.trend_in)}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                +{fmtLen(summary.peak_gain_in)} to {summary.longest_season.season}, now {fmtLen(summary.latest_season.trend_in)}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#131822] p-4">
              <div className="font-mono-num text-[11px] uppercase tracking-wider text-sky-400">Sock Swing</div>
              <div className="mt-1 font-mono-num text-2xl sm:text-3xl font-bold text-white">
                {fmtLen(sock_summary.peak_season.trend_in)} → {fmtLen(sock_summary.lowest_season.trend_in)}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                −{fmtLen(sock_summary.peak_drop_in)} to {sock_summary.lowest_season.season}, now {fmtLen(sock_summary.latest_season.trend_in)}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#131822] p-4">
              <div className="font-mono-num text-[11px] uppercase tracking-wider text-emerald-400">Paired 81-Year Dataset</div>
              <div className="mt-1 font-mono-num text-2xl sm:text-3xl font-bold text-white">
                {summary.total_observations.toLocaleString()} / {sock_summary.total_observations.toLocaleString()}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                Shorts &amp; sock measurements · {summary.unique_players.toLocaleString()} players
              </div>
            </div>
          </section>
        ) : (
          <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-[#131822] p-4">
              <div className="font-mono-num text-[11px] uppercase tracking-wider text-blue-400">Shortest Era Trend</div>
              <div className="mt-1 font-mono-num text-2xl sm:text-3xl font-bold text-white">
                {fmtLen(summary.shortest_season.trend_in)}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                Low in <span className="text-slate-200 font-medium">{summary.shortest_season.season}</span> (mean{' '}
                {fmtLen(summary.shortest_season.mean_in)})
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#131822] p-4">
              <div className="font-mono-num text-[11px] uppercase tracking-wider text-rose-400">Peak Baggy Trend</div>
              <div className="mt-1 font-mono-num text-2xl sm:text-3xl font-bold text-white">
                {fmtLen(summary.longest_season.trend_in)}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                Peak in <span className="text-slate-200 font-medium">{summary.longest_season.season}</span> (+
                {fmtLen(summary.peak_gain_in)} from low)
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#131822] p-4">
              <div className="font-mono-num text-[11px] uppercase tracking-wider text-emerald-400">Current 2026–27</div>
              <div className="mt-1 font-mono-num text-2xl sm:text-3xl font-bold text-white">
                {fmtLen(summary.latest_season.trend_in)}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                {fmtLen(summary.modern_pullback_in)} shorter than baggy peak
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#131822] p-4">
              <div className="font-mono-num text-[11px] uppercase tracking-wider text-amber-400">League-Wide Scale &amp; 3D Pose</div>
              <div className="mt-1 font-mono-num text-2xl sm:text-3xl font-bold text-white">
                {summary.total_observations.toLocaleString()}
              </div>
              <div className="mt-1 text-xs text-slate-400">
                {summary.unique_players.toLocaleString()} players · {summary.avg_per_season}/yr · {pose_analysis.pct_with_3d_pose.toFixed(0)}% 3D pose
              </div>
            </div>
          </section>
        )}

        {/* ================= MAIN ANALYTICAL CHART ================= */}
        <section className="rounded-2xl border border-slate-800/90 bg-[#131822] p-4 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-slate-800/80">
            <div>
              <div
                className={`flex items-center gap-2 text-xs font-mono-num uppercase tracking-widest ${
                  studyMode === 'socks' ? 'text-cyan-400' : 'text-amber-400'
                }`}
              >
                <TrendingUp className="h-4 w-4" />
                {studyMode === 'socks'
                  ? '3D Tibia-Corrected Sock Height Over Time (1946–2027)'
                  : studyMode === 'both'
                    ? 'Dual-Axis Mirror Curve: NBA Shorts Outseam vs. Sock Height (1946–2027)'
                    : '3D Pose-Corrected Shorts Length Over Time (1946–2027)'}
              </div>
              <h2 className="mt-0.5 font-display text-2xl sm:text-3xl font-bold tracking-wide text-white">
                Click or Drag Anywhere on the Chart to Scrub the Timeline
              </h2>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {studyMode === 'shorts' && (
                <div className="inline-flex rounded-lg border border-slate-700/80 bg-[#0e121a] p-0.5 text-xs">
                  {(
                    [
                      ['outseam', 'Outseam'],
                      ['pct_height', '% Height'],
                      ['hem_to_knee', 'vs. Knee'],
                    ] as [ChartMetric, string][]
                  ).map(([mKey, mLabel]) => (
                    <button
                      key={mKey}
                      type="button"
                      onClick={() => setMetric(mKey)}
                      className={`rounded-md px-2.5 py-1 font-medium transition ${
                        metric === mKey ? 'bg-slate-700 text-white' : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {mLabel}
                    </button>
                  ))}
                </div>
              )}

              {studyMode === 'socks' && (
                <div className="inline-flex rounded-lg border border-slate-700/80 bg-[#0e121a] p-0.5 text-xs">
                  {(
                    [
                      ['sock_height', 'Above Ankle'],
                      ['pct_shin', '% of Shin'],
                      ['above_shoe', 'Above Shoe'],
                    ] as [SockChartMetric, string][]
                  ).map(([mKey, mLabel]) => (
                    <button
                      key={mKey}
                      type="button"
                      onClick={() => setSockMetric(mKey)}
                      className={`rounded-md px-2.5 py-1 font-medium transition ${
                        sockMetric === mKey ? 'bg-cyan-500/25 text-cyan-200' : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {mLabel}
                    </button>
                  ))}
                </div>
              )}

              <button
                type="button"
                onClick={() => setShowPlayersScatter((v) => !v)}
                className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                  showPlayersScatter
                    ? studyMode === 'socks'
                      ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200'
                      : 'border-amber-500/40 bg-amber-500/10 text-amber-200'
                    : 'border-slate-700 bg-[#0e121a] text-slate-400'
                }`}
              >
                Density Dots
              </button>

              {studyMode !== 'both' && (
                <div className="inline-flex rounded-lg border border-slate-700/80 bg-[#0e121a] p-0.5 text-xs">
                  {(
                    [
                      ['standard', 'Era'],
                      ['pose', 'Color: Pose'],
                      ['position', 'Color: Pos'],
                    ] as [ColorMode, string][]
                  ).map(([ck, cl]) => (
                    <button
                      key={ck}
                      type="button"
                      onClick={() => setColorMode(ck)}
                      className={`rounded-md px-2 py-1 font-medium transition ${
                        colorMode === ck ? 'bg-sky-500/25 text-sky-200' : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {cl}
                    </button>
                  ))}
                </div>
              )}

              {showBandsButton && (
                <button
                  type="button"
                  onClick={() => setShowBands((v) => !v)}
                  className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                    showBands
                      ? studyMode === 'socks'
                        ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200'
                        : 'border-amber-500/40 bg-amber-500/10 text-amber-200'
                      : 'border-slate-700 bg-[#0e121a] text-slate-400'
                  }`}
                >
                  {studyMode === 'both' ? '95% CI Bands' : 'IQR & 95% CI'}
                </button>
              )}

              {studyMode !== 'both' && showBandsButton && (
                <button
                  type="button"
                  onClick={() => setShowRaw2D((v) => !v)}
                  className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                    showRaw2D
                      ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-200'
                      : 'border-slate-700 bg-[#0e121a] text-slate-400'
                  }`}
                >
                  Raw 2D Baseline
                </button>
              )}

              <select
                value={poseFilter}
                onChange={(e) => setPoseFilter(e.target.value as PoseFilter)}
                aria-label="Filter chart dots by body pose"
                className="rounded-lg border border-slate-700 bg-[#0e121a] px-2 py-1.5 text-xs text-slate-200 focus:border-amber-400 focus:outline-none"
              >
                <option value="all">All Poses</option>
                <option value="standing_upright">Standing</option>
                <option value="walking_jogging">Jogging</option>
                <option value="dribbling_crouching">Crouching</option>
                <option value="jumping_shooting">Jumping</option>
              </select>

              <select
                value={chartPosFilter}
                onChange={(e) => setChartPosFilter(e.target.value)}
                aria-label="Filter chart dots by position"
                className="rounded-lg border border-slate-700 bg-[#0e121a] px-2 py-1.5 text-xs text-slate-200 focus:border-amber-400 focus:outline-none"
              >
                <option value="all">All Positions</option>
                {['PG', 'SG', 'SF', 'PF', 'C'].map((p) => (
                  <option key={p} value={p}>
                    {p} Only
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="mt-3">
            <ShortsTrendChart
              seasons={seasons}
              eras={activeEras}
              milestones={activeMilestones}
              selectedIndex={selectedIdx}
              onSelectIndex={(idx) => {
                setIsPlaying(false)
                setSelectedIdx(idx)
              }}
              unit={unit}
              studyMode={studyMode}
              metric={metric}
              sockMetric={sockMetric}
              showPlayers={showPlayersScatter}
              showBands={showBands}
              colorMode={colorMode}
              showRaw2D={showRaw2D}
              poseFilter={poseFilter}
              posFilter={chartPosFilter}
              correlationR={sock_summary?.shorts_socks_trend_r_since_1965}
            />
          </div>

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
            <div className="flex flex-wrap items-center gap-4">
              {studyMode === 'both' ? (
                <>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-1 w-5 rounded bg-amber-400" />
                    Shorts Outseam Trend (Left Axis)
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-1 w-5 rounded bg-cyan-400" />
                    Sock Height Trend Above Ankle (Right Axis)
                  </span>
                  {showPlayersScatter && (
                    <>
                      <span className="inline-flex items-center gap-1.5">
                        <span className="h-2 w-2 rounded-full bg-amber-400" />
                        Shorts Points ({summary.total_observations.toLocaleString()})
                      </span>
                      <span className="inline-flex items-center gap-1.5">
                        <span className="h-2 w-2 rounded-full bg-cyan-400" />
                        Sock Points ({sock_summary?.total_observations.toLocaleString() ?? 0})
                      </span>
                    </>
                  )}
                </>
              ) : (
                <>
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className={`h-1 w-5 rounded bg-gradient-to-r ${
                        studyMode === 'socks'
                          ? 'from-blue-400 via-cyan-400 to-violet-400'
                          : 'from-blue-400 via-amber-400 to-emerald-400'
                      }`}
                    />
                    {studyMode === 'socks' ? '3D Tibia-Corrected Sock Trend' : '3D Pose-Corrected Shorts Trend'}
                  </span>
                  {showRaw2D && (
                    <span className="inline-flex items-center gap-1.5">
                      <span className="h-0.5 w-5 border-t-2 border-dashed border-slate-400" />
                      Uncorrected Raw 2D Trend
                    </span>
                  )}
                  {showBands && showBandsButton && (
                    <span className="inline-flex items-center gap-1.5">
                      <span
                        className={`h-2.5 w-4 rounded border ${
                          studyMode === 'socks'
                            ? 'bg-cyan-400/25 border-cyan-400/50'
                            : 'bg-amber-400/30 border-amber-400/50'
                        }`}
                      />
                      IQR (25–75%) &amp; 95% CI
                    </span>
                  )}
                  {colorMode === 'pose' ? (
                    <span className="inline-flex items-center gap-3">
                      <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-sky-400" />Standing</span>
                      <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-emerald-400" />Jogging</span>
                      <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-amber-400" />Crouching</span>
                      <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-violet-400" />Jumping</span>
                    </span>
                  ) : colorMode === 'position' ? (
                    <span className="inline-flex items-center gap-3">
                      <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-sky-400" />PG</span>
                      <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-emerald-400" />SG</span>
                      <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-amber-400" />SF</span>
                      <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-orange-400" />PF</span>
                      <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-rose-400" />C</span>
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full bg-slate-400/50" />
                      Individual Photos ({(studyMode === 'socks' ? sock_summary?.total_observations ?? 0 : summary.total_observations).toLocaleString()}) · Baseline bars = sample density
                    </span>
                  )}
                </>
              )}
            </div>
            <span className="font-mono-num">Tip: ← / → arrow keys or Space to play</span>
          </div>
        </section>

        {/* ================= INTERACTIVE TIMELINE EXPLORER ================= */}
        <section className="rounded-2xl border border-slate-800/90 bg-[#131822] p-5 sm:p-6 space-y-6">
          <div className="space-y-3 border-b border-slate-800 pb-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={() => {
                    if (selectedIdx >= seasons.length - 1) setSelectedIdx(0)
                    setIsPlaying((p) => !p)
                  }}
                  className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 font-semibold text-sm text-[#0e1116] shadow-lg transition ${
                    studyMode === 'socks'
                      ? 'bg-cyan-400 shadow-cyan-500/20 hover:bg-cyan-300'
                      : 'bg-amber-400 shadow-amber-500/20 hover:bg-amber-300'
                  }`}
                >
                  {isPlaying ? <Pause className="h-4 w-4 fill-current" /> : <Play className="h-4 w-4 fill-current" />}
                  {isPlaying ? 'Pause' : 'Play 81 Years'}
                </button>

                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    aria-label="Previous season"
                    disabled={selectedIdx === 0}
                    onClick={() => {
                      setIsPlaying(false)
                      setSelectedIdx((i) => Math.max(0, i - 1))
                    }}
                    className="rounded-lg border border-slate-700 bg-[#19202e] p-2 text-slate-200 disabled:opacity-35 hover:border-amber-400/60"
                  >
                    <ChevronLeft className="h-4 w-4" />
                  </button>
                  <button
                    type="button"
                    aria-label="Next season"
                    disabled={selectedIdx === seasons.length - 1}
                    onClick={() => {
                      setIsPlaying(false)
                      setSelectedIdx((i) => Math.min(seasons.length - 1, i + 1))
                    }}
                    className="rounded-lg border border-slate-700 bg-[#19202e] p-2 text-slate-200 disabled:opacity-35 hover:border-amber-400/60"
                  >
                    <ChevronRight className="h-4 w-4" />
                  </button>
                </div>

                <select
                  value={playSpeedMs}
                  onChange={(e) => setPlaySpeedMs(Number(e.target.value))}
                  aria-label="Playback speed"
                  className="rounded-lg border border-slate-700 bg-[#19202e] px-2.5 py-2 font-mono-num text-xs text-slate-300 focus:border-amber-400 focus:outline-none"
                >
                  <option value={700}>Slow</option>
                  <option value={420}>1× Speed</option>
                  <option value={220}>2× Fast</option>
                </select>
              </div>

              <button
                type="button"
                onClick={() => setShowCvOverlays((v) => !v)}
                className={`inline-flex items-center gap-2 rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                  showCvOverlays
                    ? studyMode === 'socks'
                      ? 'border-cyan-400/60 bg-cyan-400/15 text-cyan-200'
                      : 'border-amber-400/60 bg-amber-400/15 text-amber-200'
                    : 'border-slate-700 bg-[#19202e] text-slate-300 hover:text-white'
                }`}
              >
                <Layers className="h-4 w-4" />
                CV Measurement Overlays: {showCvOverlays ? 'ON' : 'OFF'}
              </button>
            </div>

            <div className="pt-1">
              <input
                type="range"
                min={0}
                max={seasons.length - 1}
                value={selectedIdx}
                onChange={(e) => {
                  setIsPlaying(false)
                  setSelectedIdx(Number(e.target.value))
                }}
                aria-label="Select NBA season"
                className="timeline-slider w-full"
              />
              <div className="mt-2 flex flex-wrap items-center justify-between gap-1">
                {decadeJumps.map((yr) => {
                  const idx = seasons.findIndex((s) => s.start_year === yr)
                  if (idx < 0) return null
                  const isActive = Math.abs(currentSeason.start_year - yr) <= 4
                  return (
                    <button
                      key={yr}
                      type="button"
                      onClick={() => {
                        setIsPlaying(false)
                        setSelectedIdx(idx)
                      }}
                      className={`rounded px-2 py-0.5 font-mono-num text-[11px] transition ${
                        isActive
                          ? studyMode === 'socks'
                            ? 'bg-cyan-400/20 text-cyan-300 font-semibold'
                            : 'bg-amber-400/20 text-amber-300 font-semibold'
                          : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                      }`}
                    >
                      {yr}
                    </button>
                  )
                })}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 xl:grid-cols-[295px_1fr]">
            {/* Left Sticky Column: Live Animated Dual-Garment Silhouette */}
            <div className="xl:sticky xl:top-14 xl:self-start flex flex-col justify-between rounded-xl border border-slate-800 bg-[#0f141d] p-4">
              <div>
                <div className="flex items-center justify-between">
                  <span
                    className="rounded-full px-2.5 py-0.5 font-mono-num text-[10px] font-semibold uppercase tracking-wider"
                    style={{
                      backgroundColor: `${currentEra?.color ?? '#f59e0b'}22`,
                      color: currentEra?.color ?? '#f59e0b',
                    }}
                  >
                    {currentEra?.short_name}
                  </span>
                  {currentSeason.in_progress && (
                    <span className="rounded bg-emerald-500/20 px-2 py-0.5 font-mono-num text-[10px] text-emerald-300">
                      IN PROGRESS
                    </span>
                  )}
                </div>

                <div className="mt-2 flex items-baseline justify-between gap-2">
                  <h3 className="font-display text-4xl font-extrabold tracking-tight text-white">
                    {currentSeason.season}
                  </h3>
                  <div className="text-right font-mono-num leading-tight">
                    <div className="text-sm font-bold text-amber-300">{fmtLen(silhouetteOutseam)} shorts</div>
                    {silhouetteSock !== null && (
                      <div className="text-sm font-bold text-cyan-300">{fmtLen(silhouetteSock)} sock</div>
                    )}
                  </div>
                </div>

                <p className="mt-1 text-xs leading-relaxed text-slate-400">{currentEra?.summary}</p>
              </div>

              <div className="my-3">
                <ShortsSilhouette
                  season={currentSeason.season}
                  startYear={currentSeason.start_year}
                  outseamIn={silhouetteOutseam}
                  sockHeightIn={silhouetteSock}
                  sockStriped={silhouetteSockStriped}
                  referenceHeightIn={silhouetteHeight}
                  playerLabel={silhouetteLabel}
                  unit={unit}
                  shortestIn={summary.shortest_season.trend_in}
                  longestIn={summary.longest_season.trend_in}
                  eraColor={eras.find((e) => e.id === currentSeason.era_id)?.color ?? '#f59e0b'}
                  emphasize={studyMode}
                />
              </div>

              {focusedPlayer ? (
                <button
                  type="button"
                  onClick={() => setFocusedPlayerId(null)}
                  className="w-full rounded-lg border border-amber-500/40 bg-amber-500/10 py-1.5 text-xs font-medium text-amber-200 hover:bg-amber-500/20"
                >
                  Reset to {currentSeason.season} Season Mean
                </button>
              ) : (
                <div className="space-y-2">
                  <div className="grid grid-cols-3 gap-1.5 rounded-lg border border-slate-800/90 bg-[#141a26] p-2 text-center font-mono-num">
                    <div>
                      <div className="text-[10px] text-slate-400">{studyMode === 'socks' ? 'SOCK ± CI' : 'SHORTS ± CI'}</div>
                      <div className={`text-xs font-bold ${studyMode === 'socks' ? 'text-cyan-300' : 'text-white'}`}>
                        {studyMode === 'socks' && currentSeason.sock ? fmtLen(currentSeason.sock.mean_in) : fmtLen(currentSeason.mean_in)}
                      </div>
                      <div className="text-[9.5px] text-slate-400">
                        ±{fmtLen(studyMode === 'socks' ? sockCiHalfIn : ciHalfIn)}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-slate-400">IQR</div>
                      <div className={`text-xs font-bold ${studyMode === 'socks' ? 'text-cyan-300' : 'text-amber-300'}`}>
                        {studyMode === 'socks' && currentSeason.sock ? fmtLen(currentSeason.sock.q25_in) : fmtLen(currentSeason.q25_in)}
                      </div>
                      <div className="text-[9.5px] text-slate-400">
                        to {studyMode === 'socks' && currentSeason.sock ? fmtLen(currentSeason.sock.q75_in) : fmtLen(currentSeason.q75_in)}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-slate-400">{studyMode === 'socks' ? 'STYLE' : 'LEAGUE'}</div>
                      {studyMode === 'socks' && currentSeason.sock ? (
                        <>
                          <div className="text-xs font-bold text-amber-300">{currentSeason.sock.stripes_pct.toFixed(0)}% str</div>
                          <div className="text-[9.5px] text-violet-300">{currentSeason.sock.tights_pct.toFixed(0)}% tights</div>
                        </>
                      ) : (
                        <>
                          <div className="text-xs font-bold text-sky-300">
                            {currentSeason.n_unique_players}
                            {currentSeason.roster_total_players ? `/${currentSeason.roster_total_players}` : ''}
                          </div>
                          <div className="text-[9.5px] text-slate-400">
                            {currentSeason.coverage_pct !== undefined ? `${currentSeason.coverage_pct}% roster` : `${currentSeason.n_players} photos`}
                          </div>
                        </>
                      )}
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Right Column: Full-Season Cohort Gallery */}
            <div className="flex flex-col">
              <div className="mb-3 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="font-display text-2xl font-bold tracking-wide text-white">
                      {currentSeason.season} Verified Cohort ({currentSeason.n_players} shorts ·{' '}
                      {currentSeason.sock?.n_obs ?? 0} socks · {currentSeason.n_unique_players}
                      {currentSeason.roster_total_players
                        ? ` / ${currentSeason.roster_total_players} NBA players · ${currentSeason.coverage_pct}%`
                        : ' players'}
                      )
                    </h3>
                    <p className="mt-0.5 flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-xs text-slate-400">
                      <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                      <span>
                        Showing{' '}
                        <strong className="text-emerald-300">
                          {licensedSeasonPlayers.length} licensed CC/Public Domain{' '}
                          {licensedSeasonPlayers.length === 1 ? 'photo' : 'photos'}
                        </strong>{' '}
                        (all <strong className="text-slate-200">{currentSeason.n_players}</strong> measured players are
                        plotted in charts &amp; stats; unlicensed editorial photos are omitted)
                      </span>
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <div className="relative">
                      <Search className="pointer-events-none absolute left-2 top-2 h-3.5 w-3.5 text-slate-400" />
                      <input
                        type="text"
                        value={cohortSearch}
                        onChange={(e) => {
                          setCohortSearch(e.target.value)
                          setVisibleLimit(25)
                        }}
                        placeholder="Find player or team..."
                        className="w-40 rounded-lg border border-slate-700 bg-[#0f141d] py-1 pl-7 pr-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-amber-400 focus:outline-none"
                      />
                    </div>
                    <select
                      value={cohortPosFilter}
                      onChange={(e) => {
                        setCohortPosFilter(e.target.value)
                        setVisibleLimit(25)
                      }}
                      aria-label="Filter season cohort by position"
                      className="rounded-lg border border-slate-700 bg-[#0f141d] px-2 py-1 font-mono-num text-xs text-slate-200 focus:border-amber-400 focus:outline-none"
                    >
                      <option value="all">All Pos</option>
                      {['PG', 'SG', 'SF', 'PF', 'C'].map((p) => (
                        <option key={p} value={p}>{p}</option>
                      ))}
                    </select>
                    <select
                      value={cohortSort}
                      onChange={(e) => setCohortSort(e.target.value as CohortSort)}
                      aria-label="Sort season cohort"
                      className="rounded-lg border border-slate-700 bg-[#0f141d] px-2 py-1 font-mono-num text-xs text-slate-200 focus:border-amber-400 focus:outline-none"
                    >
                      <option value="mp">Sort: Minutes</option>
                      <option value="tallest_sock">Sort: Tallest Socks</option>
                      <option value="shortest_sock">Sort: Shortest Socks</option>
                      <option value="longest">Sort: Longest Shorts</option>
                      <option value="shortest">Sort: Shortest Shorts</option>
                      <option value="tallest">Sort: Tallest Player</option>
                    </select>
                  </div>
                </div>

                {/* Gallery View / Pose Tabs */}
                <div className="flex flex-wrap gap-1.5 text-[11px] font-medium">
                  {(
                    [
                      ['all', `All (${filteredSeasonPlayers.length})`],
                      ['has_sock', `With Socks (${sockCountInSeason})`],
                      ['grouped', `By Player (${groupedPlayers.length})`],
                      ['standing_upright', 'Standing'],
                      ['dribbling_crouching', 'Crouching'],
                      ['jumping_shooting', 'Jumping'],
                      ['multi', 'Multi-Photo'],
                    ] as [GalleryTab, string][]
                  ).map(([tKey, tLabel]) => (
                    <button
                      key={tKey}
                      type="button"
                      onClick={() => {
                        setGalleryTab(tKey)
                        setVisibleLimit(25)
                      }}
                      className={`rounded-lg border px-2.5 py-1 transition ${
                        galleryTab === tKey
                          ? tKey === 'has_sock'
                            ? 'border-cyan-400/60 bg-cyan-400/15 text-cyan-200'
                            : 'border-amber-400/60 bg-amber-400/15 text-amber-200'
                          : 'border-slate-800 bg-[#0f141d] text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {tLabel}
                    </button>
                  ))}
                </div>
              </div>

              {loadingSeason ? (
                <div className="rounded-xl border border-slate-800 bg-[#0f141d] p-10 text-center font-mono-num text-xs text-slate-400">
                  Loading {currentSeason.season} cohort...
                </div>
              ) : galleryTab === 'grouped' ? (
                <>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                    {groupedPlayers.slice(0, visibleLimit).map((g) => (
                      <div key={g.name} className="rounded-xl border border-slate-800 bg-[#141923] p-3 space-y-2.5">
                        <div className="flex items-start justify-between gap-2">
                          <div>
                            <div className="font-display text-lg font-bold text-white leading-tight">{g.name}</div>
                            <div className="text-[11px] text-slate-400">
                              {g.samples[0].pos ? `${g.samples[0].pos} · ` : ''}
                              {g.samples[0].height_display} · {g.samples[0].team || 'NBA'}
                            </div>
                          </div>
                          <div className="text-right font-mono-num">
                            <div className="text-sm font-bold text-amber-300">{fmtLen(g.meanIn)}</div>
                            <div className="text-[10px] text-slate-400 flex items-center justify-end gap-1">
                              <Users className="h-3 w-3" /> {g.samples.length} {g.samples.length === 1 ? 'photo' : 'photos'}
                            </div>
                          </div>
                        </div>
                        <div className="grid grid-cols-3 gap-1.5">
                          {g.samples.map((p) => {
                            const src = getPhotoSrc(p)
                            if (!src) return null
                            return (
                              <button
                                key={p.id}
                                type="button"
                                onClick={() => setModalPlayer(p)}
                                className="group relative overflow-hidden rounded-lg border border-slate-800 bg-[#0c1018] text-left hover:border-amber-400/60"
                              >
                                <img
                                  src={src}
                                  alt={p.player_name}
                                  loading="lazy"
                                  referrerPolicy="no-referrer"
                                  onError={(e) => {
                                    const img = e.currentTarget
                                    if (p.image_url && img.src !== p.image_url) img.src = p.image_url
                                  }}
                                  className="h-24 w-full object-cover object-top"
                                />
                                <div className="p-1 font-mono-num text-[9.5px]">
                                  <div className="font-bold text-amber-300">{fmtLen(p.outseam_in)}</div>
                                  {p.sock && <div className="font-bold text-cyan-300">{fmtLen(p.sock.sock_height_in)} sk</div>}
                                </div>
                              </button>
                            )
                          })}
                        </div>
                      </div>
                    ))}
                  </div>
                  {groupedPlayers.length > visibleLimit && (
                    <button
                      type="button"
                      onClick={() => setVisibleLimit((v) => v + 30)}
                      className="mt-4 self-center rounded-xl border border-slate-700 bg-[#18202e] px-5 py-2 font-mono-num text-xs font-semibold text-amber-300 hover:border-amber-400"
                    >
                      Show More Players ({groupedPlayers.length - visibleLimit} remaining)
                    </button>
                  )}
                </>
              ) : licensedSeasonPlayers.length === 0 ? (
                <div className="rounded-xl border border-slate-800 bg-[#0f141d] p-5 space-y-4">
                  <div className="flex items-start gap-2.5 text-xs text-slate-300">
                    <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                    <p className="leading-relaxed">
                      <strong className="text-white">No open-licensed CC / Public Domain photos</strong> are available
                      to display for <strong className="text-amber-300">{currentSeason.season}</strong>. All{' '}
                      <strong className="text-white">{currentSeason.n_players}</strong> measured players (
                      {currentSeason.sock?.n_obs ?? 0} with socks) remain included in every chart, trendline, and
                      table — click any measured player below to animate their exact shorts &amp; socks on the
                      silhouette.
                    </p>
                  </div>
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
                    {filteredAllMeasuredPlayers.slice(0, visibleLimit).map((p) => {
                      const active = focusedPlayerId === p.id
                      return (
                        <button
                          key={p.id}
                          type="button"
                          onClick={() => setFocusedPlayerId((prev) => (prev === p.id ? null : p.id))}
                          className={`rounded-lg border p-2.5 text-left transition ${
                            active
                              ? 'border-amber-400/70 bg-amber-500/10'
                              : 'border-slate-800 bg-[#141a26] hover:border-slate-600'
                          }`}
                        >
                          <div className="truncate font-display text-base font-bold text-white">{p.player_name}</div>
                          <div className="truncate font-mono-num text-[10px] text-slate-400">
                            {p.pos ? `${p.pos} · ` : ''}
                            {p.height_display} · {p.team || 'NBA'}
                          </div>
                          <div className="mt-1.5 flex items-center justify-between font-mono-num text-[11px]">
                            <span className="font-bold text-amber-300">{fmtLen(p.outseam_in)}</span>
                            <span className="font-semibold text-cyan-300">
                              {p.sock ? `${fmtLen(p.sock.sock_height_in)} sk` : '—'}
                            </span>
                          </div>
                        </button>
                      )
                    })}
                  </div>
                  {filteredAllMeasuredPlayers.length > visibleLimit && (
                    <div className="flex justify-center">
                      <button
                        type="button"
                        onClick={() => setVisibleLimit((v) => v + 24)}
                        className="rounded-xl border border-slate-700 bg-[#18202e] px-4 py-1.5 font-mono-num text-xs font-semibold text-amber-300 hover:border-amber-400"
                      >
                        Show More Measured Players ({filteredAllMeasuredPlayers.length - visibleLimit} remaining)
                      </button>
                    </div>
                  )}
                </div>
              ) : visibleCards.length === 0 ? (
                <div className="rounded-xl border border-slate-800 bg-[#0f141d] p-8 text-center text-xs text-slate-400">
                  No licensed CC/Public Domain photos in {currentSeason.season} match these filters.
                </div>
              ) : (
                <>
                  <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5">
                    {visibleCards.slice(0, visibleLimit).map((p) => (
                      <PlayerPhotoCard
                        key={p.id}
                        player={p}
                        unit={unit}
                        showOverlay={showCvOverlays}
                        isFocused={focusedPlayerId === p.id}
                        onFocus={() => setFocusedPlayerId((prev) => (prev === p.id ? null : p.id))}
                        onOpenModal={() => setModalPlayer(p)}
                        studyMode={studyMode}
                      />
                    ))}
                  </div>
                  {visibleCards.length > visibleLimit && (
                    <div className="mt-4 flex justify-center gap-2">
                      <button
                        type="button"
                        onClick={() => setVisibleLimit((v) => v + 25)}
                        className="rounded-xl border border-slate-700 bg-[#18202e] px-5 py-2 font-mono-num text-xs font-semibold text-amber-300 hover:border-amber-400"
                      >
                        Show 25 More ({visibleCards.length - visibleLimit} remaining)
                      </button>
                      <button
                        type="button"
                        onClick={() => setVisibleLimit(visibleCards.length)}
                        className="rounded-xl border border-slate-800 bg-[#0f141d] px-4 py-2 font-mono-num text-xs text-slate-300 hover:border-slate-600"
                      >
                        Show All {visibleCards.length}
                      </button>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        </section>

        {/* ================= POSITION & HEIGHT ANALYTICS ================= */}
        {activePosAnalysis && activeHtAnalysis && activeHtAnalysis.length > 0 && (
          <PositionAndHeightPanel
            positionAnalysis={activePosAnalysis}
            heightAnalysis={activeHtAnalysis}
            unit={unit}
            mode={panelGarmentMode}
          />
        )}

        {/* ================= 3D BODY-POSITION ANALYSIS PANEL ================= */}
        {activePoseAnalysis && (
          <PoseAnalysisPanel
            poseAnalysis={activePoseAnalysis}
            unit={unit}
            mode={panelGarmentMode}
            onJumpToSeason={(seasonStr) => {
              const idx = seasons.findIndex((s) => s.season === seasonStr)
              if (idx >= 0) {
                setIsPlaying(false)
                setSelectedIdx(idx)
                window.scrollTo({ top: 440, behavior: 'smooth' })
              }
            }}
          />
        )}

        {/* ================= HEAD-TO-HEAD ERA COMPARISON ================= */}
        <EraCompare
          seasons={seasons}
          eras={eras}
          leftIdx={compareLeft}
          rightIdx={compareRight}
          onChangeLeft={setCompareLeft}
          onChangeRight={setCompareRight}
          unit={unit}
          shortestIn={summary.shortest_season.trend_in}
          longestIn={summary.longest_season.trend_in}
          studyMode={studyMode}
        />

        {/* ================= METHODOLOGY & COMPLETE DATA TABLE ================= */}
        <DataExplorer
          dataset={dataset}
          unit={unit}
          onJumpToSeason={(seasonStr) => {
            const idx = seasons.findIndex((s) => s.season === seasonStr)
            if (idx >= 0) {
              setIsPlaying(false)
              setSelectedIdx(idx)
              window.scrollTo({ top: 440, behavior: 'smooth' })
            }
          }}
          onInspectPlayer={handleInspectLedgerPlayer}
        />

        {/* ================= FOOTER ================= */}
        <footer className="flex flex-col gap-3 border-t border-slate-800/90 pt-6 pb-8 text-xs text-slate-400 sm:flex-row sm:items-center sm:justify-between">
          <div className="space-y-1">
            <p className="text-slate-300">
              NBA Shorts vs. Socks (1946–2027) · Measured locally on Apple Silicon with Gemini Neon &amp; open-weight vision models.
            </p>
            <p className="text-[11px] text-slate-500">
              Displayed player photos are strictly Creative Commons &amp; Public Domain works from Wikimedia Commons and Flickr; click any license badge for full attribution. Official NBA heights &amp; rosters via Basketball-Reference.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-4 shrink-0 font-mono-num text-[11px]">
            <a href="https://www.todd.sh" className="text-slate-300 transition hover:text-amber-300">
              ← todd.sh
            </a>
            <a
              href={GITHUB_WRITEUP_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-slate-300 transition hover:text-amber-300"
            >
              Writeup <ExternalLink className="h-3 w-3" />
            </a>
            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-slate-300 transition hover:text-amber-300"
            >
              GitHub <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        </footer>
      </div>

      {/* ================= FULL-SIZE 3D CV INSPECTION MODAL ================= */}
      {modalPlayer && modalPlayer.photo_licensed && getPhotoSrc(modalPlayer) && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
          onClick={() => setModalPlayer(null)}
        >
          <div
            className="relative grid max-h-[90vh] w-full max-w-4xl grid-cols-1 overflow-hidden rounded-2xl border border-slate-700 bg-[#131822] shadow-2xl md:grid-cols-[1.2fr_1fr]"
            onClick={(e) => e.stopPropagation()}
          >
            <button
              type="button"
              onClick={() => setModalPlayer(null)}
              className="absolute right-3 top-3 z-10 rounded-full bg-[#0e1116]/80 p-1.5 text-slate-300 hover:text-white"
            >
              <X className="h-5 w-5" />
            </button>

            <div className="flex items-center justify-center bg-[#090c11] p-4">
              <div
                className="relative max-h-[75vh] max-w-full"
                style={{
                  aspectRatio:
                    modalPlayer.img_width && modalPlayer.img_height
                      ? `${modalPlayer.img_width} / ${modalPlayer.img_height}`
                      : '3 / 4',
                }}
              >
                <img
                  src={getPhotoSrc(modalPlayer) ?? ''}
                  alt={modalPlayer.player_name}
                  referrerPolicy="no-referrer"
                  onError={(e) => {
                    const img = e.currentTarget
                    if (modalPlayer.image_url && img.src !== modalPlayer.image_url) {
                      img.src = modalPlayer.image_url
                    }
                  }}
                  className="block max-h-[75vh] w-full object-contain"
                />
                {showCvOverlays && modalPlayer.overlay && (
                  <PlayerOverlaySvg player={modalPlayer} unit={unit} studyMode="both" />
                )}
              </div>
            </div>

            <div className="flex flex-col justify-between overflow-y-auto p-6 space-y-4">
              <div>
                <div className="font-mono-num text-xs text-amber-400">
                  {modalPlayer.season} NBA SEASON {modalPlayer.pos ? `· ${modalPlayer.pos}` : ''}
                </div>
                <h3 className="mt-1 font-display text-3xl font-bold text-white">{modalPlayer.player_name}</h3>
                <p className="text-sm text-slate-400">
                  {modalPlayer.team || 'NBA'}
                  {modalPlayer.games ? ` · ${modalPlayer.games}G / ${modalPlayer.mp} MP` : ''}
                  {modalPlayer.honors.length ? ` · ${modalPlayer.honors.join(', ')}` : ''}
                </p>

                <div className="mt-4 grid grid-cols-3 gap-2 font-mono-num">
                  <div className="rounded-lg border border-slate-800 bg-[#0e131b] p-2.5">
                    <div className="text-[9.5px] text-slate-400">HEIGHT</div>
                    <div className="mt-0.5 text-lg font-bold text-white">{modalPlayer.height_display}</div>
                    <div className="text-[10px] text-slate-400">{modalPlayer.height_in}&quot;</div>
                  </div>
                  <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5">
                    <div className="text-[9.5px] text-amber-300/80">SHORTS 3D</div>
                    <div className="mt-0.5 text-lg font-bold text-amber-300">{fmtLen(modalPlayer.outseam_in)}</div>
                    <div className="text-[10px] text-amber-200/80">{modalPlayer.pct_height.toFixed(1)}% H</div>
                  </div>
                  <div className="rounded-lg border border-cyan-500/40 bg-cyan-500/10 p-2.5">
                    <div className="text-[9.5px] text-cyan-300/80">SOCK 3D</div>
                    <div className="mt-0.5 text-lg font-bold text-cyan-300">
                      {modalPlayer.sock ? fmtLen(modalPlayer.sock.sock_height_in) : 'N/A'}
                    </div>
                    <div className="text-[10px] text-cyan-200/80">
                      {modalPlayer.sock ? `${modalPlayer.sock.pct_shin.toFixed(0)}% shin` : 'not visible'}
                    </div>
                  </div>
                </div>

                <dl className="mt-4 space-y-2 text-xs border-t border-slate-800 pt-4">
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Shorts 3D Thigh Pitch / Adj.</dt>
                    <dd className="font-mono-num text-amber-300">
                      {modalPlayer.thigh_pitch_deg !== null ? `${modalPlayer.thigh_pitch_deg.toFixed(1)}°` : '2D'} ·{' '}
                      {modalPlayer.pose_correction_in >= 0 ? '+' : ''}
                      {fmtLen(modalPlayer.pose_correction_in)}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">3D Knee Flexion / Crouch</dt>
                    <dd className="font-mono-num text-slate-200">
                      {modalPlayer.knee_angle_deg !== null ? `${modalPlayer.knee_angle_deg.toFixed(0)}° knee` : '—'}
                      {modalPlayer.crouch_ratio_3d !== null ? ` · ${(modalPlayer.crouch_ratio_3d * 100).toFixed(0)}% upright` : ''}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Shorts Hem vs. Knee</dt>
                    <dd className="font-mono-num text-slate-200">
                      {modalPlayer.hem_to_knee_in !== null
                        ? `${modalPlayer.hem_to_knee_in > 0 ? '+' : ''}${fmtLen(modalPlayer.hem_to_knee_in)}`
                        : modalPlayer.hem_vs_knee_vlm || '—'}
                    </dd>
                  </div>

                  {modalPlayer.sock && (
                    <>
                      <div className="border-t border-slate-800/80 pt-2 flex justify-between">
                        <dt className="text-cyan-300/90">Sock 3D Tibia Pitch / Legs</dt>
                        <dd className="font-mono-num text-cyan-300">
                          {modalPlayer.sock.tibia_pitch_deg !== null ? `${modalPlayer.sock.tibia_pitch_deg.toFixed(1)}°` : '2D ratio'} ·{' '}
                          {modalPlayer.sock.legs_used} leg{modalPlayer.sock.legs_used === 'both' ? 's' : ''}
                        </dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-slate-400">Sock Visible Above Shoe</dt>
                        <dd className="font-mono-num text-slate-200">
                          {modalPlayer.sock.above_shoe_in !== null ? fmtLen(modalPlayer.sock.above_shoe_in) : '—'} · SAM{' '}
                          {(modalPlayer.sock.sock_score * 100).toFixed(0)}%
                        </dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-slate-400">Sock Style / Lower-Leg Gear</dt>
                        <dd className="font-mono-num text-slate-200">
                          {modalPlayer.sock.vlm_style.replace(/_/g, ' ')}
                          {modalPlayer.sock.has_stripes ? ' · Striped' : ''}
                          {modalPlayer.sock.wearing_tights ? ' · Tights' : ''}
                        </dd>
                      </div>
                    </>
                  )}

                  <div className="border-t border-slate-800/80 pt-2 flex justify-between">
                    <dt className="text-slate-400">Body Pose &amp; Framing</dt>
                    <dd className="font-mono-num text-slate-200">
                      {modalPlayer.pose.replace(/_/g, ' ')} · {modalPlayer.body_visibility.replace(/_/g, ' ')}
                    </dd>
                  </div>
                  {modalPlayer.license && (
                    <div className="flex justify-between gap-4">
                      <dt className="text-slate-400 shrink-0">Photo License</dt>
                      <dd className="font-mono-num text-right text-emerald-300" title={modalPlayer.license}>
                        {formatLicenseBadge(modalPlayer.license)}
                        {modalPlayer.license.startsWith('Flickr') ? ` (${modalPlayer.license})` : ''}
                      </dd>
                    </div>
                  )}
                  {modalPlayer.artist && (
                    <div className="flex justify-between gap-4">
                      <dt className="text-slate-400 shrink-0">Author / Credit</dt>
                      <dd className="truncate text-right text-slate-300" title={modalPlayer.artist}>
                        {modalPlayer.artist}
                      </dd>
                    </div>
                  )}
                </dl>
              </div>

              <div className="flex items-center justify-between gap-2 border-t border-slate-800 pt-3">
                <button
                  type="button"
                  onClick={() => setShowCvOverlays((v) => !v)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#1a2231] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-amber-400/60"
                >
                  <Ruler className="h-3.5 w-3.5 text-amber-400" />
                  {showCvOverlays ? 'Hide' : 'Show'} CV Overlays
                </button>
                {modalPlayer.source_url && (
                  <a
                    href={modalPlayer.source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-xs font-medium text-emerald-300 hover:underline"
                  >
                    <Sparkles className="h-3.5 w-3.5" /> View on {sourcePlatformName(modalPlayer.source_url)}{' '}
                    <ExternalLink className="h-3 w-3" />
                  </a>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
