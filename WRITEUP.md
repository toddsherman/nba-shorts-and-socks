# Measuring 81 Years of NBA Shorts and Socks with Local AI Models

*Live interactive explorer: [todd.sh/shortsandsocks](https://www.todd.sh/shortsandsocks)*

---

## 1. The Spark

I'm not even a basketball fan.

I couldn't tell you who won the Eastern Conference last year, and I definitely can't break down a pick-and-roll. But one day a random question popped into my head: **how much did NBA shorts actually change over time—and did sock height move in the opposite direction?**

Everybody carries a rough mental montage of NBA fashion: tiny shorts and knee-high striped tube socks in the 1970s, knee-grazing baggy shorts and disappearing ankle socks in the early 2000s, and then a quieter trim-back in the modern era. What surprised me was that nobody had actually *measured* it across every season of NBA history—turning archival photography into calibrated, pose-invariant inches from the inaugural 1946–47 BAA/NBA season right up through 2026–27.

Once the question had its hooks in me, it turned into a much more interesting engineering challenge: **could I measure thousands of NBA uniforms in 3D, entirely locally on a Mac Studio, without paying a single API inference fee for vision or audio?**

The answer was yes—resulting in **3,698 verified 3D shorts measurements** and **2,428 strictly-clean 3D sock height measurements** across all **81 NBA seasons**, an interactive 60 FPS web app, and a 1-minute vertical video narrated in my own locally-cloned voice.

---

## 2. Orchestrating a Local AI Stack with Gemini Neon

One of the defining parts of this project wasn't just which models I ran—it was **how they were orchestrated**.

I used **Gemini Neon** as the engineering orchestrator for the entire end-to-end build. Rather than treating a frontier coding agent as an autocomplete box, I paired Gemini Neon with a local catalog of open-weight models sitting on my Mac Studio so it could design, benchmark, debug, and run a multi-model pipeline autonomously:

- **Census & data engineering**: Writing polite, fully cached Basketball-Reference scrapers, Wikidata category linkers, and 9 multi-source photo harvesting waves backed by an ACID SQLite cache (`data/v3_cache.sqlite`).
- **Multi-model pipeline wiring**: Chaining six specialized local vision models across Apple Neural Engine (Swift), MLX, PyTorch MPS, and ONNX Runtime so cheap high-throughput gates (~80+ img/s) shielded heavier segmentation and vision-language models.
- **Forensic debugging of upstream CV bugs**: When initial 3D pose benchmarks looked subtly off, Gemini Neon audited the raw ONNX tensors of `rtmlib` / `RTMW3D-X`, uncovered an upstream `SimCC-Z` depth-center bug (`144` vs. `192`) plus a Z-axis sign inversion relative to Apple Vision 3D, and proved the fix with a scale-free rigid-body Left/Right femur and tibia foreshortening test.
- **Visual QA & statistical rigor**: Generating contact sheets of edge cases (full-length compression tights, raised shooting arms, occluded back legs, rescued sock poses), catching tights-bleed failures visually before locking strict zero-tolerance filters, and verifying every correlation against differencing and within-season baselines.
- **Full-stack delivery**: Building the split-bundle React/Vite/Canvas web explorer, rendering a 60 FPS programmatic vertical Short, cloning my voice locally from an interview clip, and spinning up a custom local web studio to audition and polish narration line by line.

Having a strong orchestrator driving specialized local open models turned a weekend curiosity into a surprisingly rigorous computational-fashion study.

---

## 3. Building the 81-Season NBA Census

Before measuring a single hem, I needed an authoritative ground-truth ruler. Photographs don't carry scale bars—but every NBA player has an official listed height.

Using [`scripts/build_full_nba_census.py`](scripts/build_full_nba_census.py), I assembled a complete census of every player who ever stepped on an NBA or BAA court from **1946–47 through 2026–27**:

- **81** consecutive seasons
- **5,480** unique players
- **26,252** player-seasons
- **100.0%** official listed height coverage, along with primary position (`PG`, `SG`, `SF`, `PF`, `C`), team(s), games, and minutes played from Basketball-Reference
- **2,432** Wikimedia Commons player categories linked via Wikidata (`P2685 → P373`)

One important nuance in NBA height data: before the 2019–20 season, NBA teams routinely listed players in sneakers (~1" to 1.25" taller than barefoot), whereas starting in 2019–20 the league mandated barefoot measurements. The geometric measurement engine accounts for that exact regime change when converting listed height into barefoot anthropometric proportions (`barefoot_in = height_in` for `start_year >= 2019`, adjusted downward pre-2019).

### Harvesting & Forensic Audits (Zero Era-Based Clipping)

To get genuine league-wide coverage—not just a cherry-picked gallery of 20 Hall of Famers—I ran **9 harvesting waves** combining sequential indexing of Wikimedia Commons NBA categories (24,208 valid Creative Commons/Public Domain files yielding 6,684 exact-date local candidates) with per-player-year Flickr and public archival/card photography, collecting **32,742** candidate images covering **69.0%** of all NBA player-seasons ever played.

Garbage-in would wreck an 81-year historical trend, especially if a 1990s retro tribute photo got misfiled into the 1970s or a college shot snuck into a rookie season. Every candidate passed strict **pure-metadata forensic audits** with **zero era-based statistical clipping** (no throwing away long shorts in the 1970s or short shorts in the 2000s just because they looked unusual):

- Reject web-editorial candidates whose title/URL lacked the player's last name or contradicted the player's first name.
- Scrub college, FIBA, Olympic, G-League, streetball, and retired-jersey ceremony shots via metadata and VLM verification.
- Reject images explicitly dated more than 2 years away from the target NBA season.
- Deduplicate across sources using perceptual `dhash` matching so the same photograph never double-counted.

---

## 4. The Local Model Stack

Every single image, pose, pixel mask, semantic audit, and voiceover frame was processed **locally on Apple Silicon** (a Mac Studio running MLX, PyTorch MPS, Apple Neural Engine, and ONNX Runtime). Rather than asking one giant VLM to guess inches from pixels—which is notoriously noisy—each model did the one job it excels at.

| Stage / Role | Lab / Makers | Model | Runtime & Speed | Job in the Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **Orchestrator** | **Google DeepMind** | **Gemini Neon** | Agentic orchestration | Pipeline architecture, bug discovery (`SimCC-Z`), pose benchmarks, visual QA, web app & video code |
| **Stage 0 Pre-Filter** | **Google** | **`SigLIP 2`** (`siglip2-so400m-patch14-384`) | PyTorch MPS · ~82 img/s | Zero-shot gate rejecting headshots, suits, team logos, card backs, and non-basketball frames (`31,993 → 27,638`) |
| **Fast Pose Gate & 3D Half** | **Apple** | **`Vision 3D`** (`VNDetectHumanBodyPose3DRequest`) + **`MLX`** | Compiled Swift `bin/pose3d`, 16-worker ANE · ~80–95 img/s | Rejects frames without visible lower-limb skeletons (`27,638 → 22,233`) and provides half of the shorts 3D pose ensemble; MLX powers VLM, SAM, and TTS |
| **Uniform & Tights Auditor** | **Alibaba (Qwen Team)** | **`Qwen 4 (35B)`** (`Qwen4-35B-A3B-8bit`) | Batched `mlx_vlm` (`bs=16`) · ~2.1–2.6 img/s | Authenticates real NBA game uniforms (`21,830` audited), localizes target player box, classifies pose/hem-vs-knee, and enforces strict zero-tolerance filtering of blended full-length compression tights & calf sleeves |
| **Pixel Segmentation** | **Meta AI** | **`SAM 3.1`** (`SAM3.1-Multiplex-BF16-MLX`) | Vision-feature-reusing `SAM3Fast` on MLX · ~2.6–3.1 img/s | Pixel-exact masks for `"person"`, `"basketball shorts"` (`"shorts"` pre-1983), `"sock"`, and `"shoe"` |
| **Metric 3D Whole-Body Pose** | **OpenMMLab** | **`RTMW3D-X`** (`rtmw3d-x_8xb64_cocktail14-384x288`) | ONNX Runtime CPU · 23.4 img/s | 133-keypoint 2D (including foot heels/toes) + metric camera-space 3D depth for femur & tibia pitch (`100.0%` 3D tibia lock) |
| **High-Precision 2D Joints** | **U. of Sydney / JD Explore Academy** | **`ViTPose+ Huge`** | PyTorch MPS (`bs=16`) · 47.5 img/s | Forms a confidence-weighted 2D joint consensus (`60% ViTPose+` + `40% RTMW3D-X`) resilient to occluded game limbs |
| **Voice Cloning & ASR QA** | **Alibaba** & **NVIDIA** | **`Qwen3-TTS-12Hz-1.7B-Base`** & **`parakeet-tdt-0.6b-v3`** | `mlx_audio` on MLX | Zero-shot local cloning of my voice from a YouTube interview + automated round-trip ASR stumble detection *(plus `Kokoro-82M-mlx` for the longer documentary cut)* |

### Three Engineering Tricks That Made Local Scale Practical

1. **Vision-feature-reusing `SAM3Fast` ([`scripts/sam3_fast.py`](scripts/sam3_fast.py))**: Standard `SAM3Processor.predict()` re-runs the heavy vision encoder for every text prompt (`"person"`, `"basketball shorts"`, `"shorts"`, or `"sock"`, `"shoe"`). By caching the FPN vision features once per crop and pre-caching text embeddings, `SAM3Fast` produced **bit-for-bit identical scores** at **1.47× dual-prompt throughput** (~2.6–3.1 img/s).
2. **Exact letterbox coordinate un-mapping & non-thinking batching in `Qwen 4`**: `mlx_vlm.batch_generate` at `bs=16` ran ~2.5 img/s on 384×384 aspect-preserving letterboxed images with exact box un-letterboxing back to full-resolution pixels. For the lower-leg sock audit, hooking `apply_chat_template` to pass `enable_thinking=False` natively yielded ~2.64 img/s and a 93% direct JSON parse rate.
3. **Resumable SQLite WAL caching (`data/v3_cache.sqlite`)**: Every stage checkpointed into SQLite tables (`siglip_cache`, `pose_cache`, `qwen_cache`, `cv3d_cache`, `rtmw_vitpose_cache`, `sock_qwen_cache`, and staging upgrade tables) so no GPU/ANE compute was ever repeated and every precision upgrade could be A/B benchmarked non-destructively against a full backup.

---

## 5. Catching a Subtle Upstream 3D Pose Bug (`SimCC-Z`)

The single most satisfying engineering moment of the project happened when upgrading our pose backbone from Apple Vision 3D alone to a multi-model 3D ensemble (`ViTPose+ Huge` + `RTMW3D-X` + `Apple Vision 3D`).

Early numbers from `RTMW3D-X` via `rtmlib` looked suspiciously noisy on foreshortened thighs. Instead of accepting the output at face value, Gemini Neon inspected the ONNX graph and `rtmlib`'s `SimCC` decoder—and found **two distinct coordinate bugs**:

1. **The `144` vs. `192` `SimCC-Z` center bug**: `RTMW3D-X` takes a `288 × 384` input `(W, H)` and outputs `simcc_z` with **576** depth bins (`split_ratio = 2`, so decoded coordinates span `0..288` with root center at **`144`**). Upstream `rtmlib` divided by `model_input_size[-1] / 2 = 192` (half the image *height*) instead of `144`, systematically shifting and mis-scaling every single depth value. Fixing the root-relative metric depth decode to:

   $$z_{\text{m}} = \left(\frac{\text{simcc\_z\_loc}}{144.0} - 1.0\right) \times 2.1744869$$

   immediately snapped metric depth into alignment.
2. **Z-axis sign inversion**: `RTMW3D-X` defines `+Z` *away* from the camera, while Apple Vision 3D (`VNDetectHumanBodyPose3DRequest`) defines `+Z` *toward* the camera. Negating `-z_rtmw` unified both models into the exact same right-handed camera frame before fusing them in a 50/50 3D ensemble.

To prove the fix wasn't wishful thinking, we built a **scale-free rigid-body Left/Right foreshortening benchmark** ([`scripts/benchmark_pose_ab.py`](scripts/benchmark_pose_ab.py)): on real NBA game photos where a player's left and right femurs (or tibias) are physically equal in length but pitched differently toward the camera, the ratio of their projected 2D pixel lengths *must* correlate with the ratio of `cos(pitch_3D)` predicted by the 3D pose model.

The difference was night and day:

- **Femur foreshortening**: Fixed `RTMW3D-X` hit **`r = +0.464`** (`slope = 1.15`), improving Left/Right rigid-body error by **`+11.3%`**—compared to Apple Vision 3D alone at `r = +0.293` (`-68.1%`).
- **Tibia foreshortening**: Fixed `RTMW3D-X` hit **`r = +0.274`**, **3.1× higher** than Apple Vision 3D's `r = +0.088`.

For **shorts**, pairing Apple Vision 3D and sign-aligned `RTMW3D-X` in a 50/50 3D ensemble (with `60% ViTPose+ Huge + 40% RTMW3D-X` 2D consensus joints) outperformed either model solo on paired multi-pose variance (`1.53"` vs. `1.59"` on paired groups). For **socks**, `RTMW3D-X` metric 3D tibia pitch + 2D consensus joints achieved **100.0% 3D tibia lock** across every single passed observation and rescued **+308** verified sock photos that Apple Vision had previously dropped due to occluded legs.

---

## 6. 3D Pose-Invariant Measurement Math & Precision

Basketball players don't stand at attention like mannequins—they crouch on defense, sprint in transition, lean into fadeaways, and hang sideways in mid-air. Measuring flat 2D bounding boxes would wildly distort both shorts and socks.

### Measuring Shorts: Outseam Length in 3D Camera Space

Why **outseam** (top of waistband to bottom hem along the thigh) instead of inseam? Because during the 2000s baggy era, dropped crotches made the inner seam completely unobservable in game photography, whereas the outer thigh silhouette stays visible across all 81 seasons.

In [`scripts/measure_shorts_3d.py`](scripts/measure_shorts_3d.py) and [`scripts/pose_ensemble.py`](scripts/pose_ensemble.py):

1. **Target skeleton lock & raised-arms guard**: Verify the 3D pelvis root lies within `0.17 × crop_height` of the SAM 3.1 shorts mask (preventing background defenders from hijacking the skeleton). Whenever a player shoots or dunks with fingertips above their head (`neck_y - mask_head_y > 0.90 × torso_px`), automatically disable full-body mask span scaling so raised arms never shrink pixels-per-inch.
2. **Exact 3D vertical crouch compression**: Compute the ratio between the player's camera-space vertical span (`top_head` to farthest extended ankle) and their full articulated 3D skeleton height:

   $$\text{crouch\_ratio}_{3\text{D}} = \frac{\max\bigl(|y_{\text{head}} - y_{\text{ankle},L}|,\; |y_{\text{head}} - y_{\text{ankle},R}|\bigr)}{H_{\text{articulated},3\text{D}}}$$

   Simultaneously compute per-bone un-foreshortened articulated skeleton scale (`head + torso + femur + tibia = 95.5%` of barefoot height) and hybridize with crouch-corrected full-body mask scale when they agree within 16%.
3. **Surgical occluded-thigh filter & best-leg selection**: Measure the `SAM 3.1` shorts mask along both the left and right hip-to-knee axes, requiring genuine coverage (`strip_n >= max(45, 0.08 × shorts_px)`) and dropping occluded back legs with `< 0.33×` mask coverage or `< 0.58×` span. Select the thigh with the **lowest 3D out-of-plane pitch** (or a `cos²`-weighted blend when both thighs are within `10°`).
4. **Camera-space un-foreshortening**: Correct the projected shorts length along the pelvis and chosen thigh:

   $$\text{eff\_cos} = 0.30\,\cos(\theta_{\text{torso}}) + 0.70\,\cos(\theta_{\text{thigh}}), \qquad L_{\text{outseam}} = \frac{L_{\text{2D,px}} / \text{eff\_cos}}{\text{ppi}_{3\text{D}}}$$

   Photos with extreme foreshortening (`min_thigh_pitch > 58°`), folded seated poses (`crouch_ratio_3d < 0.64`), bottom-cropped hems (`hem_y >= 965/1000`), jersey-merged waistbands, or wild 3D/2D scale divergence (`|Δ| > 4.5"`) are rejected automatically.

**Shorts precision results**:
- **3,698** verified shorts across **81/81 seasons** (`3,436 / 26,252` unique player-seasons = **13.1%** of NBA history; **1,534 / 5,480** unique players = **28.0%**; average **45.7/season**, peaking at **136** observations / **28.4%** league roster coverage in `2012–13`).
- **97.6%** 3D pose locked (up from `71.8%` with Apple Vision alone) and **97.5%** high/medium confidence.
- Within-player multi-pose SD across **200** same-player same-season multi-photo groups (`462` obs): cut from **`1.79"` → `1.62"`** mean (**`1.56"` → `1.33"`** median).

### Measuring Socks: Anatomical Ankle-to-Cuff Height (Sneaker-Invariant)

Measuring visible sock *above the shoe collar* creates a subtle historical trap: a 1950s Chuck Taylor high-top covers far more ankle than a modern low-top Kobe. Instead, [`scripts/measure_socks_3d.py`](scripts/measure_socks_3d.py) measures **anatomical height from the 3D ankle joint to the top sock cuff along the rigid tibia axis** (in inches, cm, and `% of shin`), while recording visible height above the shoe as a secondary metric.

On the zoomed lower-body crop (waist to feet) of all 3,698 photos:

1. **Zero-tolerance compression tights & calf-sleeve filtering**: Modern NBA players love full-length compression tights—reaching **48.5%** of all players in the 2020s! When black socks blend seamlessly into black tights (or white into white), any naive mask detector reads the knee as a sock cuff. Batched `Qwen 4` audits every lower-body crop to classify cuff visibility, genuine bare-shin no-show socks (preventing survivorship bias against low 1990s–2000s socks), full-length tights, calf sleeves, and classic athletic stripes. Any same-color blended tights (`tights_hide_cuff` / `blended_with_tights`) are **rejected unconditionally** from the sock height curve (while keeping clearly contrasting socks worn over tights, and tracking unbiased league-wide `tights_pct` from the full `Qwen 4` audit). We also visually and statistically audited shorts measurements among tights wearers, confirming zero compression-pants bleed into shorts (`2010–2026` within-season Tights vs. Bare shorts difference = `-0.18"` to `-0.20"`).
2. **Voronoi two-leg shin assignment & ankle-anchored components**: `SAM 3.1` segments `"sock"` and `"shoe"` masks with relative confidence gating (`sc >= max(0.28, 0.58 × top_score)`), a collapsed-profile-leg guard, **Voronoi partitioning** of pixels to the nearest tibia segment, and ankle-anchored 8-connected component filtering that discards knee pads, crossed-leg bleed, and masks climbing past the knee.
3. **Dual-estimator 3D tibia blend**: A rigid tibia-ratio estimate (`pct_shin × 0.246 × barefoot_height`) naturally cancels both 3D tibia pitch and local leg perspective zoom! Blending it 50/50 with direct 3D tibia-pitch-corrected height (`cuff_t / (px_per_inch × cos(tibia_pitch_3d))`) whenever both agree within `4.5"` produced our tightest estimator.

**Sock precision results**:
- **2,428** strictly-clean verified sock measurements across **81/81 seasons** (`2,291` unique player-seasons, `1,198` unique players; average **30.0/season**, ranging from `4` in `1947–48` to `97` in `2008–09`; **98.9%** high/medium confidence).
- **100.0%** 3D tibia pose locked (up from `72.5%` pre-upgrade, rescuing `+308` observations).
- **Cross-pose bias spread** across standing, walking/jogging, dribbling/crouching, and jumping/shooting cut in half: **`0.37"` (raw 2D) → `0.19"` (3D)**.
- **Within-player multi-pose consistency** across **116** multi-pose player-seasons (`253` obs): **`0.91"`** median SD on the rigid tibia-ratio estimator (**`1.77"`** mean / **`1.17"`** median on the 50/50 3D blend, down from `1.84"` raw 2D).

---

## 7. What 81 Years of Data Actually Show

All trend curves use a light Gaussian smoother (`σ = 1.5` seasons) over raw per-season means; both smoothed and raw numbers are shown below.

### The Two Opposite Arcs

| Era / Metric | Shorts Outseam (Smoothed / Raw) | Sock Height Above Ankle (Smoothed / Raw) | Cultural Note |
| :--- | :--- | :--- | :--- |
| **1946–47 Inaugural** | `11.09"` (`11.05"` raw) | `6.94"` (`7.48"` raw) | Short wool/cotton trunks & early crew/wool socks |
| **Shorts All-Time Low (`1974–75`)** | **`10.74"`** (`10.35"` raw) | `10.44"` (`10.43"` raw) | Peak short-shorts era |
| **Socks All-Time Peak (`1978–79`)** | `11.17"` (`11.40"` raw) | **`10.79"`** (`12.12"` raw) | **71.7%** striped socks in the 1970s |
| **Socks All-Time Trough (`1998–99`)** | `17.07"` (`17.52"` raw) | **`3.89"`** (`3.83"` raw) | **`-6.90"`** plunge; stripes fall to **0.2%** in 2000s |
| **Shorts All-Time Peak (`2004–05`)** | **`18.52"`** (`18.83"` raw) | `4.20"` (`4.69"` raw) | **`+7.78"`** baggy explosion past the knee |
| **Modern (`2026–27`)** | **`16.59"`** (`16.73"` raw) | **`5.28"`** (`5.14"` raw) | **`-1.93"`** shorts pullback · **`+1.39"`** sock rebound · **48.5%** compression tights in 2020s |

### Decade-by-Decade Breakdown (Raw Observation Means)

| Decade | Shorts Mean (`n`) | Socks Mean (`n`) | `Shorts + Socks` | Striped Socks | Compression Tights *(unbiased VLM)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1940s** | `11.06"` (`46`) | `6.09"` (`36`) | `17.14"` | `25.0%` | `2.2%` |
| **1950s** | `11.11"` (`170`) | `6.31"` (`124`) | `17.42"` | `15.3%` | `2.4%` |
| **1960s** | `11.25"` (`157`) | `9.07"` (`133`) | `20.31"` | `38.3%` | `1.9%` |
| **1970s** | `10.98"` (`187`) | `10.33"` (`127`) | `21.31"` | **`71.7%`** | `5.3%` |
| **1980s** | `12.32"` (`329`) | `7.83"` (`233`) | `20.15"` | `30.9%` | `3.0%` |
| **1990s** | `15.99"` (`477`) | `4.55"` (`361`) | `20.54"` | `3.9%` | `1.9%` |
| **2000s** | `18.33"` (`675`) | `4.33"` (`550`) | `22.66"` | **`0.2%`** | `7.3%` |
| **2010s** | `17.97"` (`1,146`) | `5.40"` (`654`) | `23.38"` | `5.0%` | `36.1%` |
| **2020s** | `16.52"` (`511`) | `5.77"` (`210`) | `22.29"` | `2.9%` | **`48.5%`** |

### Finding 1: The Inverse Mirror (`r = -0.93`)

In the very earliest post-war decades (`1946–1964`), both shorts (`~11"`) and socks (`~6"`) were relatively short. Then in the mid-1960s, the tube-sock boom took off—and for the next **60+ years (`1965–2026`)**, NBA shorts and NBA socks locked into a near-exact inverse mirror:

- **Smoothed correlation (`1965–2026`)**: **`r = -0.93`** (`-0.934`, **`R² = 87.3%`**, `p = 1.5 × 10⁻²⁸`)
- **Raw unsmoothed season means (`1965–2026`)**: **`r = -0.90`** (`-0.902`, `R² = 81.4%`, `p = 1.3 × 10⁻²³`)
- **All 81 seasons (`1946–2026` raw)**: `r = -0.73` (`-0.730`)

Wait—any statistician looking at two smooth time series immediately asks: *could this just be a spurious trend correlation?* We tested two tough stress tests, and the inverse relationship survived both:

1. **5-year differencing (`1965–2026`)**: Comparing 5-year *changes* in shorts against 5-year *changes* in socks still yields **`r = -0.51`** (`p < 0.0001` overlapping; **`r = -0.60`, `p = 0.037`** across 12 strictly non-overlapping 5-year windows).
2. **Post-2005 modern reversal**: After shorts peaked in `2004–05` and began shrinking again, socks didn't stay flat—they reversed upward in lockstep (**`r = -0.70`** smoothed, **`r = -0.57`** raw, `p = 0.0055`).

### Finding 2: Conservation of Leg Fabric (`21.7" ± 1.12"`)

Add the smoothed shorts outseam and sock height together from **1965 through 2026**, and something wild pops out: even as shorts swung by **nearly 8 inches** and socks swung by **nearly 7 inches**, their sum stayed remarkably steady at **`21.7"`** (`21.71"`, **`SD = 1.12"`** population / `1.13"` sample).

Why? Two competing hypotheses immediately come to mind:
- **Individual trade-off**: Within any season, maybe players who wear shorter shorts personally hike up taller socks to keep a constant amount of bare skin.
- **Generational silhouette wave**: Or maybe the whole league moves together as a macro aesthetic wave, with zero trade-off at the individual player level.

Because we have exact paired shorts-and-socks measurements on the very same photographs, we could test this directly. Across **2,424** paired player-photos in seasons with `n ≥ 5` (and all **2,428** paired photos across all 81 seasons), the within-season demeaned individual correlation is completely flat: **`r = -0.03`** (`-0.032`, `p = 0.11`).

That settles it: **the conservation of leg fabric is a generational silhouette wave (`r = -0.93`), not individual players compensating for bare skin (`r = -0.03`).**

### Finding 3: Height & Position Scaling Is Pure Anatomy

Do centers wear longer shorts than point guards? In raw inches, yes: era-adjusted, `7'0"+` players wear shorts **`+0.95"`** longer than league average while players `< 6'2"` wear shorts **`-1.09"`** shorter (a `2.04"` spread), and Centers (`+0.70"`) sit `1.39"` longer than Point Guards (`-0.69"`).

Yet express those exact same measurements as a **percentage of player height**, and the spread vanishes: `< 6'2"` players average **`20.4%`** of their height, and `7'0"+` players average **`20.2%`**. Uniform outseam scales almost purely with human leg geometry—in fact, Point Guards wear slightly *longer* shorts proportionally (`21.1%` vs. Centers at `19.9%`).

---

## 8. Interactive Web Explorer & Cloned-Voice Vertical Short

Data sitting in SQLite isn't half as fun as scrubbing through it yourself, so I built two interactive outputs on top of the verified database:

### 60 FPS Split-Bundle Web Explorer ([todd.sh/shortsandsocks](https://www.todd.sh/shortsandsocks))

Built in React 19, TypeScript, Tailwind CSS, and Vite (`web/`), engineered to keep all 3,698 shorts + 2,428 sock scatter points silky-smooth at 60 FPS:

- **Split data architecture** ([`scripts/export_web_dataset_v3.py`](scripts/export_web_dataset_v3.py)): A compact core manifest (`nba_shorts_dataset.json`), **81 lazy-loaded per-season detail payloads** with adjacent-season prefetching, and a searchable unified ledger with CSV export.
- **HiDPI `<canvas>` scatter engine** beneath SVG axes, switching live between **Shorts**, **Sock Height**, and **Shorts vs. Socks Dual-Axis Mirror** modes with a neutral white playhead and neutral era bands so amber stays exclusively for shorts and cyan stays exclusively for socks.
- **Live animated dual-garment silhouette** synchronized with the timeline scrubber, plus clickable player photo cards showing pixel-exact `SAM 3.1` polygons, 3D pose skeletons, and full kinematics telemetry.

### 1-Minute Vertical Short & Local Audio Review Studio

I also wanted to share the story as a punchy ~1-minute `9:16` vertical video (`exports/nba_shorts_vs_socks_vertical_short.mp4`, `1080×1920` @ 60 FPS) narrated in **my own locally-cloned voice**—without using any cloud voice-cloning service:

- **Voice cloning + round-trip ASR**: Using **Alibaba's `Qwen3-TTS-12Hz-1.7B-Base`** (Apache 2.0 on MLX) conditioned on clean solo clips from a YouTube interview of mine, paired with **NVIDIA's `parakeet-tdt-0.6b-v3`** for automatic round-trip speech-to-text verification so any stumbled word triggered an automatic retry.
- **Guaranteed falling down-tone closer**: Cloned TTS voices notoriously love ending final sentences on an awkward upward lilt. By pairing a falling-cadence reference clip with a 2-sentence declarative prompt sliced cleanly in the `120 ms` inter-sentence valley—and scoring every take with a harmonic-safe autocorrelation F0 pitch tracker—the final line (*"81 years of NBA style, measured season by season."*) landed on an unmistakable declarative drop.
- **Local Audio Review & Take Studio** ([`scripts/audio_review_studio.py`](scripts/audio_review_studio.py)): Rather than re-rendering 60 FPS video every time a single pause or word sounded off, Gemini Neon built a zero-dependency local web app (`http://127.0.0.1:5179/`) splitting the narration into 12 cached per-sentence WAVs with waveform scrubbing, per-sentence comments, live pause-after & pitch-preserving tempo sliders, and on-demand 3-take local regeneration in ~6–9 seconds per line.
- **Programmatic 60 FPS motion graphics** ([`scripts/render_vertical_short.py`](scripts/render_vertical_short.py)): Every frame—rapid full-screen CC/PD legend flips with glowing `SAM 3.1` masks, a frame-synced 6-lab AI model spotlight, the 81-season silhouette + scatter scrub, and the leg-fabric conservation proof—is rendered deterministically in Python + `ffmpeg` directly from exact beat timestamps.

---

## 9. Photo Licensing & Open-Source Release

I care deeply about respecting photographers' rights when publishing a computer-vision project openly.

- **Derived factual measurements (open)**: All **3,698 shorts** and **2,428 sock** numerical measurements, season averages, confidence intervals, and pose statistics are factual analytical outputs and are published openly in full.
- **Publicly displayed photography (strictly Public Domain / Creative Commons)**: Of the 3,698 verified measurements, **972** come from strictly open commercial-safe license sources (967 Wikimedia Commons Public Domain / CC0 / CC BY / CC BY-SA files plus 5 open-CC / CC0 Flickr files; excluding all non-commercial/no-derivs and All-Rights-Reserved photos), while the remaining editorial/web archival candidates were used strictly for local measurement computation and visual QA. Only **verified Public Domain and Creative Commons photographs** (with attribution and source links) are displayed publicly on [todd.sh/shortsandsocks](https://www.todd.sh/shortsandsocks), embedded in the videos, or linked in the open-source repository.

---

*Built with curiosity, Apple Silicon, six open computer-vision models, local voice cloning, and **Gemini Neon** orchestrating the whole ride.*
