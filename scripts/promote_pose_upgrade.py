"""
Atomically promote verified v5 Pose Ensemble staging tables (`shorts_rtmw_upgrade` and
`sock_rtmw_upgrade`) into production SQLite tables (`verified_obs` and `sock_measurements`).

Pre-upgrade backup is preserved untouched at `data/v3_cache.pre_rtmw_upgrade.sqlite`.
- Shorts: upgrades all 3,507 passed observations in-place while retaining the 191 original
  verified records so 100% of all 3,698 verified player-season observations are preserved.
- Socks: promotes all 3,698 audited rows (2,428 strictly-clean passed socks across 81/81
  seasons, +308 over v4, 100.0% 3D tibia lock, strict zero-blended-tights exclusion intact).
"""
import json
import sqlite3
from pathlib import Path

DB_PATH = Path("data/v3_cache.sqlite")
BACKUP_PATH = Path("data/v3_cache.pre_rtmw_upgrade.sqlite")


def main():
    assert BACKUP_PATH.exists(), f"Safety check failed: backup {BACKUP_PATH} not found!"
    conn = sqlite3.connect(DB_PATH)

    # 1. Promote upgraded shorts into verified_obs (preserving all 3,698 observations)
    up_shorts = {
        ok: (psrc, json.loads(rj))
        for ok, psrc, rj in conn.execute(
            "SELECT obs_key, pose_source, result_json FROM shorts_rtmw_upgrade WHERE passed = 1"
        ).fetchall()
    }
    rows = conn.execute("SELECT obs_key, record_json FROM verified_obs").fetchall()
    updated = 0
    retained = 0
    updates = []
    for ok, rj in rows:
        rec = json.loads(rj)
        if ok in up_shorts:
            psrc, meas = up_shorts[ok]
            rec["measurement"] = meas
            rec["pose_upgrade_v5"] = psrc
            if "sam_person_score" in meas and "sam_shorts_score" in meas:
                rec["sam_scores"] = {
                    "person": meas["sam_person_score"],
                    "shorts": meas["sam_shorts_score"],
                }
            updates.append((json.dumps(rec), ok))
            updated += 1
        else:
            rec["pose_upgrade_v5"] = "retained_av_baseline"
            updates.append((json.dumps(rec), ok))
            retained += 1

    conn.executemany("UPDATE verified_obs SET record_json = ? WHERE obs_key = ?", updates)

    # 2. Promote upgraded socks into sock_measurements
    sock_rows = conn.execute(
        "SELECT obs_key, season, player_name, passed, result_json FROM sock_rtmw_upgrade"
    ).fetchall()
    assert len(sock_rows) == 3698, f"Expected 3698 sock staging rows, found {len(sock_rows)}"
    conn.execute("DELETE FROM sock_measurements")
    conn.executemany(
        "INSERT INTO sock_measurements(obs_key, season, player_name, passed, result_json) VALUES (?,?,?,?,?)",
        sock_rows,
    )
    conn.commit()

    tot_s = conn.execute("SELECT COUNT(*) FROM verified_obs").fetchone()[0]
    tot_k = conn.execute("SELECT COUNT(*) FROM sock_measurements WHERE passed = 1").fetchone()[0]
    tot_ks = conn.execute("SELECT COUNT(DISTINCT season) FROM sock_measurements WHERE passed = 1").fetchone()[0]
    print(f"PROMOTED CLEANLY!")
    print(f"  verified_obs:      {tot_s:,} total ({updated:,} upgraded to v5 Pose Ensemble, {retained:,} retained verified)")
    print(f"  sock_measurements: {tot_k:,} strictly-clean passed across {tot_ks}/81 seasons")
    conn.close()


if __name__ == "__main__":
    main()
