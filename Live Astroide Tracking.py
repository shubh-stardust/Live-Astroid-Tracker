import math
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from astropy.time import Time, TimeDelta
from astroquery.jplhorizons import Horizons
from IPython.display import HTML, display

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# None = plot ALL ~37,000-40,000+ confirmed & provisional NEOs.
# Lower (e.g., 15000) only if your browser tab runs low on memory.
MAX_DISPLAY_NEOS: Optional[int] = None
BACKGROUND_ORBIT_LINES_N = 40

OBLIQUITY_RAD = math.radians(23.43928)
GM_SUN_AU_DAY = 0.0002959122082855911
AU_KM = 149_597_870.7
LD_KM = 384_400.0
AU_TO_LD = AU_KM / LD_KM
DAY_SEC = 86_400.0

SPECTRAL_PALETTE = {
    "C": ("#38bdf8", "Carbonaceous (C-complex: hydrated silicates)"),
    "B": ("#60a5fa", "Carbonaceous (B-type: volatile-rich)"),
    "S": ("#f59e0b", "Silicaceous (S-complex: Fe-Mg silicates)"),
    "Q": ("#fbbf24", "Ordinary Chondrite-like (Q-type)"),
    "V": ("#e2e8f0", "Basaltic / Vestoid (V-type)"),
    "M": ("#cbd5e1", "Metallic (M-type: Ni-Fe core)"),
    "X": ("#94a3b8", "X-complex (E/M/P-type)"),
    "D": ("#ef4444", "Primitive Organic-Rich (D-type)"),
    "A": ("#fb923c", "Olivine-Dominated (A-type)"),
    "Unknown": ("#22c55e", "Unclassified Spectrum"),
}

# Built-in fallback sample IASC Astrometrica 80-column MPCReport
SAMPLE_IASC_MPC_REPORT = """\
     P10X9A1  C2026 11 25.10417 05 14 22.41 +21 44 12.8          19.4 R      F51
     P10X9A1  C2026 11 25.11806 05 14 23.18 +21 44 19.2          19.3 R      F51
     P10X9A1  C2026 11 25.13194 05 14 23.95 +21 44 25.5          19.5 R      F51
     P10X9A1  C2026 11 25.14583 05 14 24.71 +21 44 31.9          19.4 R      F51
     IASC002  C2026 11 25.20100 11 32 10.12 -08 15 44.1          20.1 w      F52
     IASC002  C2026 11 25.22183 11 32 09.40 -08 15 39.8          20.0 w      F52
"""

# Shared compact hover template (prevents duplicating HTML tags 40,000 times)
NEO_HOVER_TEMPLATE = (
    "<b>%{customdata[0]}</b><br>"
    "<i>%{customdata[1]}</i><br>"
    "<b>[Spectrometry]</b> %{customdata[2]}<br>"
    "<b>[Photometry]</b> H: %{customdata[3]} | Est V: %{customdata[4]} | Alb: %{customdata[5]} | D: %{customdata[6]} km<br>"
    "<b>[Astrometry]</b> RA: %{customdata[7]}° | Dec: %{customdata[8]}° | Δ Earth: %{customdata[9]} AU<br>"
    "<b>[Kinematics]</b> Orb: %{customdata[10]} km/s | Rel Earth: %{customdata[11]} km/s<br>"
    "<b>[Trajectory]</b> a=%{customdata[12]} AU, e=%{customdata[13]}, i=%{customdata[14]}° | MOID: %{customdata[15]} AU"
    "<extra></extra>"
)


# ==============================================================================
# 1. ORBITAL MECHANICS, ASTROMETRY & PHOTOMETRY HELPERS
# ==============================================================================
def deg_to_hms(ra_deg: float) -> str:
    h_tot = (ra_deg % 360.0) / 15.0
    h = int(h_tot)
    m_tot = (h_tot - h) * 60.0
    m = int(m_tot)
    return f"{h:02d}h {m:02d}m {(m_tot - m) * 60.0:05.2f}s"


def deg_to_dms(dec_deg: float) -> str:
    sign = "+" if dec_deg >= 0 else "-"
    d_tot = abs(dec_deg)
    d = int(d_tot)
    m_tot = (d_tot - d) * 60.0
    m = int(m_tot)
    return f"{sign}{d:02d}° {m:02d}' {(m_tot - m) * 60.0:04.1f}\""


def get_earth_state(jd: float) -> Tuple[np.ndarray, np.ndarray]:
    try:
        earth = Horizons(id="399", location="@sun", epochs=jd)
        vec = earth.vectors()
        pos = np.array([float(vec["x"][0]), float(vec["y"][0]), float(vec["z"][0])])
        vel = np.array([float(vec["vx"][0]), float(vec["vy"][0]), float(vec["vz"][0])]) * (AU_KM / DAY_SEC)
        return pos, vel
    except Exception:
        df_e = pd.DataFrame([{
            "a": 1.000001018, "e": 0.0167086, "i": 0.00005,
            "om": -11.26064, "w": 114.20783, "ma": 357.51716, "epoch": 2451545.0
        }])
        pos, vel = vectorized_propagate(df_e, jd)
        return pos[0], vel[0]


def vectorized_propagate(df: pd.DataFrame, target_jd: float) -> Tuple[np.ndarray, np.ndarray]:
    a = df["a"].to_numpy(dtype=np.float64)
    e = df["e"].to_numpy(dtype=np.float64)
    inc = np.radians(df["i"].to_numpy(dtype=np.float64))
    om = np.radians(df["om"].to_numpy(dtype=np.float64))
    w = np.radians(df["w"].to_numpy(dtype=np.float64))
    ma0 = np.radians(df["ma"].to_numpy(dtype=np.float64))
    epoch = df["epoch"].to_numpy(dtype=np.float64)

    n = np.sqrt(GM_SUN_AU_DAY / (a ** 3))
    M = np.mod(ma0 + n * (target_jd - epoch), 2.0 * np.pi)

    E = np.where(e < 0.8, M, np.pi)
    for _ in range(14):
        E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))

    cos_E, sin_E = np.cos(E), np.sin(E)
    sqrt_1_e2 = np.sqrt(np.clip(1.0 - e ** 2, 0.0, 1.0))

    r_mag = a * (1.0 - e * cos_E)
    x_orb = a * (cos_E - e)
    y_orb = a * sqrt_1_e2 * sin_E

    v_scale = np.sqrt(GM_SUN_AU_DAY * a) / r_mag
    vx_orb = -v_scale * sin_E
    vy_orb = v_scale * sqrt_1_e2 * cos_E

    cos_O, sin_O = np.cos(om), np.sin(om)
    cos_w, sin_w = np.cos(w), np.sin(w)
    cos_i, sin_i = np.cos(inc), np.sin(inc)

    Px = cos_O * cos_w - sin_O * sin_w * cos_i
    Py = sin_O * cos_w + cos_O * sin_w * cos_i
    Pz = sin_w * sin_i

    Qx = -cos_O * sin_w - sin_O * cos_w * cos_i
    Qy = -sin_O * sin_w + cos_O * cos_w * cos_i
    Qz = cos_w * sin_i

    pos_au = np.column_stack([x_orb * Px + y_orb * Qx, x_orb * Py + y_orb * Qy, x_orb * Pz + y_orb * Qz])
    vel_kms = np.column_stack([vx_orb * Px + vy_orb * Qx, vx_orb * Py + vy_orb * Qy, vx_orb * Pz + vy_orb * Qz]) * (AU_KM / DAY_SEC)
    return pos_au, vel_kms


def vectorized_astrometry_and_photometry(
    pos_au: np.ndarray,
    vel_kms: np.ndarray,
    H_arr: np.ndarray,
    G_arr: np.ndarray,
    earth_pos: np.ndarray,
    earth_vel: np.ndarray,
) -> Dict[str, np.ndarray]:
    delta_vec = pos_au - earth_pos
    delta_au = np.linalg.norm(delta_vec, axis=1)
    r_au = np.linalg.norm(pos_au, axis=1)

    cos_eps, sin_eps = math.cos(OBLIQUITY_RAD), math.sin(OBLIQUITY_RAD)
    ex = delta_vec[:, 0]
    ey = delta_vec[:, 1] * cos_eps - delta_vec[:, 2] * sin_eps
    ez = delta_vec[:, 1] * sin_eps + delta_vec[:, 2] * cos_eps

    ra_deg = np.mod(np.degrees(np.arctan2(ey, ex)), 360.0)
    dec_deg = np.degrees(np.arcsin(np.clip(ez / np.maximum(delta_au, 1e-12), -1.0, 1.0)))

    dot_rd = np.einsum("ij,ij->i", pos_au, delta_vec)
    cos_alpha = np.clip(dot_rd / np.maximum(r_au * delta_au, 1e-12), -1.0, 1.0)
    alpha = np.clip(np.arccos(cos_alpha), 1e-6, math.pi - 1e-3)
    tan_half = np.tan(0.5 * alpha)
    phi1 = np.exp(-3.33 * (tan_half ** 0.63))
    phi2 = np.exp(-1.87 * (tan_half ** 1.22))
    phase_term = -2.5 * np.log10(np.maximum((1.0 - G_arr) * phi1 + G_arr * phi2, 1e-12))
    v_mag = H_arr + 5.0 * np.log10(np.maximum(r_au * delta_au, 1e-12)) + phase_term

    return {
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "delta_au": delta_au,
        "v_mag": v_mag,
        "orb_speed": np.linalg.norm(vel_kms, axis=1),
        "rel_speed": np.linalg.norm(vel_kms - earth_vel, axis=1),
    }


def generate_orbit_curve(
    a: float, e: float, inc_deg: float, om_deg: float, w_deg: float, n_pts: int = 120
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nu = np.linspace(0, 2 * np.pi, n_pts)
    r = (a * (1.0 - e ** 2)) / (1.0 + e * np.cos(nu))
    x_orb, y_orb = r * np.cos(nu), r * np.sin(nu)

    inc, om, w = map(math.radians, (inc_deg, om_deg, w_deg))
    cos_O, sin_O = math.cos(om), math.sin(om)
    cos_w, sin_w = math.cos(w), math.sin(w)
    cos_i, sin_i = math.cos(inc), math.sin(inc)

    P = np.array([cos_O * cos_w - sin_O * sin_w * cos_i, sin_O * cos_w + cos_O * sin_w * cos_i, sin_w * sin_i])
    Q = np.array([-cos_O * sin_w - sin_O * cos_w * cos_i, -sin_O * sin_w + cos_O * cos_w * cos_i, cos_w * sin_i])
    return np.outer(x_orb, P) + np.outer(y_orb, Q), (a * (1.0 - e)) * P, -(a * (1.0 + e)) * P


def radec_to_ecliptic_unit(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    ux, uy, uz = math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)
    return np.array([
        ux,
        uy * math.cos(OBLIQUITY_RAD) + uz * math.sin(OBLIQUITY_RAD),
        -uy * math.sin(OBLIQUITY_RAD) + uz * math.cos(OBLIQUITY_RAD),
    ])


def build_compact_customdata(sub: pd.DataFrame) -> np.ndarray:
    """Pack compact per-asteroid parameters into a lightweight array for fast WebGL hover."""
    def fmt_arr(col: str, decimals: int) -> np.ndarray:
        vals = sub[col].to_numpy()
        return np.array([f"{v:.{decimals}f}" if pd.notna(v) else "N/A" for v in vals], dtype=object)

    pha_suffix = pd.Series(np.where(sub["is_pha"], " | ⚠️ PHA", ""), index=sub.index)
    status_class = (
        sub["status"].astype(str) + " | " + sub["class_code"].astype(str) + pha_suffix
    ).to_numpy(dtype=object)

    return np.column_stack([
        sub["full_name"].to_numpy(dtype=object),
        status_class,
        sub["spec_raw"].to_numpy(dtype=object),
        fmt_arr("H", 2),
        fmt_arr("v_mag", 2),
        fmt_arr("albedo", 3),
        fmt_arr("diam_km", 3),
        fmt_arr("ra_deg", 3),
        fmt_arr("dec_deg", 3),
        fmt_arr("delta_au", 4),
        fmt_arr("orb_speed", 2),
        fmt_arr("rel_speed", 2),
        fmt_arr("a", 3),
        fmt_arr("e", 3),
        fmt_arr("i", 1),
        fmt_arr("moid", 4),
    ])


# ==============================================================================
# 2. DATA LOADERS: ALL JPL NEOs, LIVE SBDB FALLBACK, MPC NEOCP & IASC REPORTS
# ==============================================================================
def fetch_all_jpl_neos() -> pd.DataFrame:
    url = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
    fields = [
        "spkid", "full_name", "pdes", "name", "kind", "class", "pha",
        "a", "e", "i", "om", "w", "ma", "epoch", "q", "ad", "per_y",
        "moid", "moid_ld", "H", "G", "albedo", "diameter", "rot_per",
        "BV", "spec_B", "spec_T", "n_obs_used"
    ]
    print("1/3 Downloading ALL Confirmed & Provisional NEOs from NASA JPL SBDB...")
    r = requests.get(url, params={"sb-group": "neo", "fields": ",".join(fields)}, timeout=60)
    r.raise_for_status()
    payload = r.json()
    df = pd.DataFrame(payload["data"], columns=payload["fields"])

    num_cols = [
        "a", "e", "i", "om", "w", "ma", "epoch", "q", "ad", "per_y",
        "moid", "moid_ld", "H", "G", "albedo", "diameter", "rot_per", "BV"
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["a", "e", "i", "om", "w", "ma", "epoch"]).copy()
    df = df[(df["a"] > 0.05) & (df["e"] >= 0.0) & (df["e"] < 0.9999)].reset_index(drop=True)

    for col in ("full_name", "pdes", "name", "spkid"):
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["is_confirmed"] = df["kind"].astype(str).str.endswith("n")
    df["is_pha"] = df["pha"].astype(str).str.upper() == "Y"
    df["status"] = np.where(df["is_confirmed"], "Confirmed (Numbered)", "Provisional (Unnumbered)")

    spec_raw = df["spec_B"].fillna(df["spec_T"]).fillna("Unmeasured").astype(str).str.strip()
    df["spec_raw"] = np.where(spec_raw == "", "Unmeasured", spec_raw)
    first_char = df["spec_raw"].str[0].str.upper()
    df["spec_key"] = np.where(first_char.isin(list(SPECTRAL_PALETTE.keys())), first_char, "Unknown")

    pv = df["albedo"].fillna(0.14).clip(lower=0.01)
    est_diam = (1329.0 / np.sqrt(pv)) * (10.0 ** (-0.2 * df["H"].fillna(22.0)))
    df["diam_km"] = df["diameter"].fillna(est_diam)
    df = df.rename(columns={"class": "class_code"})

    print(
        f"    -> {len(df):,} NEOs loaded "
        f"({int(df['is_confirmed'].sum()):,} Confirmed, "
        f"{int((~df['is_confirmed']).sum()):,} Provisional, "
        f"{int(df['is_pha'].sum()):,} PHAs)."
    )
    return df


def fetch_single_sbdb_fallback(query: str, target_jd: float, earth_pos: np.ndarray, earth_vel: np.ndarray) -> Optional[dict]:
    try:
        r = requests.get("https://ssd-api.jpl.nasa.gov/sbdb.api", params={"sstr": query, "phys-par": "1"}, timeout=12)
        if not r.ok or "orbit" not in r.json():
            return None
        data = r.json()
        el = {x["name"]: float(x["value"]) for x in data["orbit"].get("elements", []) if x.get("value") is not None}
        phys = {p["name"]: p["value"] for p in data.get("phys_par", []) if p.get("value") is not None}
        if not all(k in el for k in ("a", "e", "i", "om", "w", "ma")) or el["e"] >= 0.9999:
            return None

        epoch_jd = float(data["orbit"].get("epoch", 2460000.5))
        row_dict = {k: el[k] for k in ("a", "e", "i", "om", "w", "ma")}
        row_dict["epoch"] = epoch_jd
        one_df = pd.DataFrame([row_dict])
        pos_au, vel_kms = vectorized_propagate(one_df, target_jd)
        H_val = float(phys["H"]) if "H" in phys else np.nan
        G_val = float(phys["G"]) if "G" in phys else 0.15
        astro = vectorized_astrometry_and_photometry(
            pos_au, vel_kms, np.array([H_val if not np.isnan(H_val) else 20.0]),
            np.array([G_val]), earth_pos, earth_vel
        )
        obj_meta = data.get("object", {})
        spec_raw = str(phys.get("spec_B") or phys.get("spec_T") or "Unmeasured")
        first_c = spec_raw[0].upper() if spec_raw else "U"
        spec_key = first_c if first_c in SPECTRAL_PALETTE else "Unknown"
        albedo = float(phys["albedo"]) if "albedo" in phys else np.nan
        diam = float(phys["diameter"]) if "diameter" in phys else (
            (1329.0 / math.sqrt(albedo if not np.isnan(albedo) else 0.14)) * (10 ** (-0.2 * (H_val if not np.isnan(H_val) else 20.0)))
        )
        moid = float(data["orbit"]["moid"]) if data["orbit"].get("moid") else np.nan
        return {
            "full_name": obj_meta.get("fullname", query).strip(),
            "pdes": str(obj_meta.get("des", query)),
            "status": "Confirmed (Numbered)" if str(obj_meta.get("kind", "")).endswith("n") else "Provisional (Unnumbered)",
            "class_code": obj_meta.get("orbit_class", {}).get("code", "SBDB"),
            "is_pha": bool(obj_meta.get("pha", False)),
            "n_obs_used": data["orbit"].get("n_obs_used", "N/A"),
            "spec_raw": spec_raw, "spec_key": spec_key,
            "H": H_val, "G": G_val, "v_mag": float(astro["v_mag"][0]),
            "albedo": albedo, "BV": float(phys["BV"]) if "BV" in phys else np.nan,
            "rot_per": float(phys["rot_per"]) if "rot_per" in phys else np.nan,
            "diam_km": diam,
            "ra_deg": float(astro["ra_deg"][0]), "dec_deg": float(astro["dec_deg"][0]),
            "delta_au": float(astro["delta_au"][0]),
            "orb_speed": float(astro["orb_speed"][0]), "rel_speed": float(astro["rel_speed"][0]),
            "a": el["a"], "e": el["e"], "i": el["i"], "om": el["om"], "w": el["w"], "ma": el["ma"],
            "q": el["a"] * (1.0 - el["e"]), "ad": el["a"] * (1.0 + el["e"]),
            "per_y": el["a"] ** 1.5, "moid": moid,
            "moid_ld": moid * AU_TO_LD if not np.isnan(moid) else np.nan,
            "x": float(pos_au[0, 0]), "y": float(pos_au[0, 1]), "z": float(pos_au[0, 2]),
            "vx": float(vel_kms[0, 0]), "vy": float(vel_kms[0, 1]), "vz": float(vel_kms[0, 2]),
        }
    except Exception:
        return None


def fetch_mpc_neocp_candidates(earth_pos: np.ndarray, assumed_dist_au: float = 0.15) -> List[dict]:
    print("2/3 Fetching live unconfirmed NEO candidates from MPC NEOCP...")
    candidates = []
    for url in [
        "https://www.minorplanetcenter.net/iau/NEO/neocp.json",
        "https://data.minorplanetcenter.net/Extended_Files/neocp.json",
    ]:
        try:
            r = requests.get(url, timeout=15)
            if r.ok:
                for row in r.json():
                    ra, dec = row.get("R.A.") or row.get("ra"), row.get("Decl.") or row.get("dec")
                    if ra is None or dec is None:
                        continue
                    ra_f, dec_f = float(ra), float(dec)
                    pos = earth_pos + assumed_dist_au * radec_to_ecliptic_unit(ra_f, dec_f)
                    desig = str(row.get("Temp_Desig", "NEOCP")).strip()
                    candidates.append({
                        "raw_desig": desig, "name": f"{desig} (NEOCP)",
                        "score": row.get("Score", "N/A"), "ra_deg": ra_f, "dec_deg": dec_f,
                        "v_mag": row.get("V", "N/A"), "H_mag": row.get("H", "N/A"),
                        "n_obs": row.get("NObs", "N/A"), "arc": row.get("Arc", "N/A"),
                        "delta_au": assumed_dist_au, "pos_au": pos,
                        "sightline": np.vstack([earth_pos, pos]),
                    })
                if candidates:
                    print(f"    -> {len(candidates)} live MPC NEOCP unconfirmed candidates loaded.")
                    return candidates
        except Exception:
            continue

    try:
        r = requests.get("https://www.minorplanetcenter.net/iau/NEO/neocp.txt", timeout=15)
        if r.ok:
            raw_rows = []
            for line in r.text.splitlines():
                if len(line) < 50:
                    continue
                try:
                    raw_rows.append((
                        line[0:7].strip(), line[8:11].strip(),
                        float(line[26:34].strip()), float(line[35:43].strip()),
                        line[44:49].strip(),
                    ))
                except Exception:
                    continue
            if raw_rows:
                is_hours = max(x[2] for x in raw_rows) <= 24.1
                for desig, score, ra_v, dec_v, v_val in raw_rows:
                    ra_deg = ra_v * 15.0 if is_hours else ra_v
                    pos = earth_pos + assumed_dist_au * radec_to_ecliptic_unit(ra_deg, dec_v)
                    candidates.append({
                        "raw_desig": desig, "name": f"{desig} (NEOCP)",
                        "score": score, "ra_deg": ra_deg, "dec_deg": dec_v,
                        "v_mag": v_val, "H_mag": "N/A", "n_obs": "N/A", "arc": "N/A",
                        "delta_au": assumed_dist_au, "pos_au": pos,
                        "sightline": np.vstack([earth_pos, pos]),
                    })
                print(f"    -> {len(candidates)} live MPC NEOCP candidates loaded.")
    except Exception as exc:
        print(f"    -> MPC NEOCP skipped ({exc}).")
    return candidates


def parse_iasc_mpc_reports(
    report_paths: Optional[List[str]], earth_pos: np.ndarray, assumed_dist_au: float = 0.25
) -> List[dict]:
    print("3/3 Parsing IASC Astrometrica MPC reports...")
    texts = []
    if report_paths:
        for path in report_paths:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    texts.append((os.path.basename(path), f.read()))
    if not texts:
        texts.append(("Sample_IASC_MPCReport.txt", SAMPLE_IASC_MPC_REPORT))

    grouped: Dict[str, List[dict]] = {}
    for fname, content in texts:
        for line in content.splitlines():
            if len(line) < 77 or line.startswith(("COD", "CON", "OBS", "MEA", "TEL", "NET", "ACK", "AC2", "COM", "NUM")):
                continue
            desig = line[0:12].strip()
            date_str = line[15:32].strip()
            ra_str = line[32:44].strip()
            dec_str = line[44:56].strip()
            mag_str = line[65:70].strip()
            band = line[70:71].strip() or "R"
            stn = line[77:80].strip()
            try:
                year, month, day_frac = date_str.split()
                day_int = int(float(day_frac))
                frac = float(day_frac) - day_int
                t_obs = (
                    Time(f"{int(year):04d}-{int(month):02d}-{day_int:02d}T00:00:00", format="isot")
                    + TimeDelta(frac, format="jd")
                )
                rh, rm, rs = map(float, ra_str.split())
                ra_deg = (rh + rm / 60.0 + rs / 3600.0) * 15.0
                dec_sign = -1.0 if dec_str.startswith("-") else 1.0
                dd, dm, ds = map(float, dec_str.lstrip("+-").split())
                dec_deg = dec_sign * (dd + dm / 60.0 + ds / 3600.0)
                mag = float(mag_str) if mag_str else None
                grouped.setdefault(desig, []).append({
                    "jd": t_obs.jd, "ra_deg": ra_deg, "dec_deg": dec_deg,
                    "mag": mag, "band": band, "stn": stn, "file": fname
                })
            except Exception:
                continue

    iasc_objects = []
    for desig, obs in grouped.items():
        obs.sort(key=lambda x: x["jd"])
        first, last = obs[0], obs[-1]
        dt_min = (last["jd"] - first["jd"]) * 1440.0
        dra = (last["ra_deg"] - first["ra_deg"]) * math.cos(math.radians(last["dec_deg"]))
        ddec = last["dec_deg"] - first["dec_deg"]
        sky_rate = (math.hypot(dra, ddec) * 3600.0) / dt_min if dt_min > 0 else 0.0
        est_pos = earth_pos + assumed_dist_au * radec_to_ecliptic_unit(last["ra_deg"], last["dec_deg"])
        valid_mags = [o["mag"] for o in obs if o["mag"] is not None]
        avg_mag = float(np.mean(valid_mags)) if valid_mags else None
        iasc_objects.append({
            "raw_desig": desig, "name": f"{desig} (IASC)", "file": last["file"],
            "stn": last["stn"], "band": last["band"],
            "v_mag": f"{avg_mag:.2f} ({last['band']})" if avg_mag is not None else "N/A",
            "ra_deg": last["ra_deg"], "dec_deg": last["dec_deg"],
            "sky_rate": sky_rate, "frames": len(obs),
            "delta_au": assumed_dist_au, "pos_au": est_pos,
            "sightline": np.vstack([earth_pos, est_pos]),
        })
    print(f"    -> {len(iasc_objects)} IASC Astrometrica object(s) loaded.")
    return iasc_objects


# ==============================================================================
# 3. NEOExplorer: FULL-CATALOG 3D VISUALIZATION + INSTANT TARGET SEARCH
# ==============================================================================
class NEOExplorer:
    def __init__(self, iasc_report_paths: Optional[List[str]] = None):
        self.now_jd = Time.now().jd
        self.earth_pos, self.earth_vel = get_earth_state(self.now_jd)
        self.earth_orbit, _, _ = generate_orbit_curve(1.000001, 0.0167086, 0.00005, -11.26, 114.21, n_pts=180)
        self.df = pd.DataFrame()
        self.neocp_list: List[dict] = []
        self.iasc_list: List[dict] = []
        self.base_traces: List[Any] = []
        self.load(iasc_report_paths)

    def load(self, iasc_report_paths: Optional[List[str]] = None):
        df = fetch_all_jpl_neos()
        pos_au, vel_kms = vectorized_propagate(df, self.now_jd)
        astro = vectorized_astrometry_and_photometry(
            pos_au, vel_kms,
            df["H"].fillna(22.0).to_numpy(dtype=np.float64),
            df["G"].fillna(0.15).to_numpy(dtype=np.float64),
            self.earth_pos, self.earth_vel,
        )
        df["x"], df["y"], df["z"] = np.round(pos_au[:, 0], 4), np.round(pos_au[:, 1], 4), np.round(pos_au[:, 2], 4)
        df["vx"], df["vy"], df["vz"] = vel_kms[:, 0], vel_kms[:, 1], vel_kms[:, 2]
        df["ra_deg"] = astro["ra_deg"]
        df["dec_deg"] = astro["dec_deg"]
        df["delta_au"] = astro["delta_au"]
        df["v_mag"] = astro["v_mag"]
        df["orb_speed"] = astro["orb_speed"]
        df["rel_speed"] = astro["rel_speed"]
        df["moid_ld"] = df["moid_ld"].fillna(df["moid"] * AU_TO_LD)

        df = df.sort_values("delta_au", ascending=True).reset_index(drop=True)
        if MAX_DISPLAY_NEOS is not None:
            df = df.iloc[:MAX_DISPLAY_NEOS].copy()
        self.df = df

        self.neocp_list = fetch_mpc_neocp_candidates(self.earth_pos)
        self.iasc_list = parse_iasc_mpc_reports(iasc_report_paths, self.earth_pos)
        self.base_traces = self._build_base_traces()
        total = len(self.df) + len(self.neocp_list) + len(self.iasc_list)
        print(f"\nData processing complete! Rendering 3D visual map of all {total:,} objects...\n")

    def reload_iasc(self, iasc_report_paths: List[str]):
        self.iasc_list = parse_iasc_mpc_reports(iasc_report_paths, self.earth_pos)
        self.base_traces = self._build_base_traces()
        print("IASC Astrometrica layer updated in memory.")

    def _build_base_traces(self) -> List[Any]:
        traces = []
        df = self.df

        traces.append(go.Scatter3d(
            x=[0], y=[0], z=[0], mode="markers+text", name="Sun", text=["Sun"], textposition="top center",
            marker=dict(size=12, color="#fde047", line=dict(width=2, color="#f97316")),
            hovertemplate="<b>Sun</b><br>Heliocentric Origin (0, 0, 0) AU<extra></extra>",
        ))
        traces.append(go.Scatter3d(
            x=np.round(self.earth_orbit[:, 0], 4),
            y=np.round(self.earth_orbit[:, 1], 4),
            z=np.round(self.earth_orbit[:, 2], 4),
            mode="lines", name="Earth Orbit (1 AU)",
            line=dict(color="#3b82f6", width=3), hoverinfo="skip",
        ))
        traces.append(go.Scatter3d(
            x=[round(self.earth_pos[0], 4)], y=[round(self.earth_pos[1], 4)], z=[round(self.earth_pos[2], 4)],
            mode="markers+text", name="Earth (Live)", text=["Earth"], textposition="top center",
            marker=dict(size=8, color="#2563eb", line=dict(width=1.5, color="#93c5fd")),
            hovertemplate=(
                f"<b>Earth</b><br>Pos: ({self.earth_pos[0]:.3f}, {self.earth_pos[1]:.3f}, {self.earth_pos[2]:.3f}) AU<extra></extra>"
            ),
        ))

        # PHAs
        pha_df = df[df["is_pha"]]
        if len(pha_df):
            traces.append(go.Scatter3d(
                x=pha_df["x"], y=pha_df["y"], z=pha_df["z"], mode="markers",
                name=f"⚠️ PHAs ({len(pha_df):,})",
                customdata=build_compact_customdata(pha_df),
                hovertemplate=NEO_HOVER_TEMPLATE,
                marker=dict(size=3.5, color="#ef4444", symbol="diamond", opacity=0.85),
            ))

        # Confirmed NEOs by Spectrometry
        conf_df = df[df["is_confirmed"] & (~df["is_pha"])]
        for spec_code, grp in conf_df[conf_df["spec_key"] != "Unknown"].groupby("spec_key"):
            color, _ = SPECTRAL_PALETTE[spec_code]
            traces.append(go.Scatter3d(
                x=grp["x"], y=grp["y"], z=grp["z"], mode="markers",
                name=f"Confirmed {spec_code}-type ({len(grp):,})",
                customdata=build_compact_customdata(grp),
                hovertemplate=NEO_HOVER_TEMPLATE,
                marker=dict(size=3.8, color=color, opacity=0.88),
            ))

        conf_unspec = conf_df[conf_df["spec_key"] == "Unknown"]
        if len(conf_unspec):
            traces.append(go.Scatter3d(
                x=conf_unspec["x"], y=conf_unspec["y"], z=conf_unspec["z"], mode="markers",
                name=f"Confirmed NEOs ({len(conf_unspec):,})",
                customdata=build_compact_customdata(conf_unspec),
                hovertemplate=NEO_HOVER_TEMPLATE,
                marker=dict(size=2.2, color="#22c55e", opacity=0.62),
            ))

        # Provisional NEOs
        prov_df = df[(~df["is_confirmed"]) & (~df["is_pha"])]
        if len(prov_df):
            traces.append(go.Scatter3d(
                x=prov_df["x"], y=prov_df["y"], z=prov_df["z"], mode="markers",
                name=f"Provisional NEOs ({len(prov_df):,})",
                customdata=build_compact_customdata(prov_df),
                hovertemplate=NEO_HOVER_TEMPLATE,
                marker=dict(size=1.7, color="#38bdf8", opacity=0.38),
            ))

        # Top-N closest background 3D orbits
        top_df = df.iloc[:BACKGROUND_ORBIT_LINES_N]
        ox, oy, oz = [], [], []
        for row in top_df.itertuples(index=False):
            pts, _, _ = generate_orbit_curve(row.a, row.e, row.i, row.om, row.w, n_pts=72)
            ox.extend(np.round(pts[:, 0], 4).tolist() + [None])
            oy.extend(np.round(pts[:, 1], 4).tolist() + [None])
            oz.extend(np.round(pts[:, 2], 4).tolist() + [None])
        traces.append(go.Scatter3d(
            x=ox, y=oy, z=oz, mode="lines",
            name=f"Closest {len(top_df)} Orbits",
            line=dict(color="#64748b", width=1.1), opacity=0.35, hoverinfo="skip",
        ))

        # MPC NEOCP unconfirmed candidates
        if self.neocp_list:
            nx, ny, nz, nhover, sx, sy, sz = [], [], [], [], [], [], []
            for obj in self.neocp_list:
                p, ray = obj["pos_au"], obj["sightline"]
                nx.append(round(p[0], 4)); ny.append(round(p[1], 4)); nz.append(round(p[2], 4))
                sx.extend([round(ray[0, 0], 4), round(ray[1, 0], 4), None])
                sy.extend([round(ray[0, 1], 4), round(ray[1, 1], 4), None])
                sz.extend([round(ray[0, 2], 4), round(ray[1, 2], 4), None])
                nhover.append(
                    f"<b>{obj['name']}</b><br>NEO Score: {obj['score']}% | V: {obj['v_mag']}<br>"
                    f"RA: {obj['ra_deg']:.4f}° | Dec: {obj['dec_deg']:+.4f}°"
                )
            traces.append(go.Scatter3d(
                x=sx, y=sy, z=sz, mode="lines", name="MPC NEOCP Sightlines",
                line=dict(color="#facc15", width=1.1, dash="dot"), opacity=0.45, hoverinfo="skip",
            ))
            traces.append(go.Scatter3d(
                x=nx, y=ny, z=nz, mode="markers", name=f"MPC NEOCP Unconfirmed ({len(self.neocp_list)})",
                text=nhover, hovertemplate="%{text}<extra></extra>",
                marker=dict(size=5.0, color="#facc15", symbol="cross"),
            ))

        # IASC Astrometrica detections
        if self.iasc_list:
            ix, iy, iz, inames, ihover, rx, ry, rz = [], [], [], [], [], [], [], []
            for obj in self.iasc_list:
                p, ray = obj["pos_au"], obj["sightline"]
                ix.append(round(p[0], 4)); iy.append(round(p[1], 4)); iz.append(round(p[2], 4))
                inames.append(obj["name"])
                rx.extend([round(ray[0, 0], 4), round(ray[1, 0], 4), None])
                ry.extend([round(ray[0, 1], 4), round(ray[1, 1], 4), None])
                rz.extend([round(ray[0, 2], 4), round(ray[1, 2], 4), None])
                ihover.append(
                    f"<b>{obj['name']}</b> (Stn {obj['stn']})<br>"
                    f"Mag: {obj['v_mag']} ({obj['frames']} frames) | Rate: {obj['sky_rate']:.2f} \"/min<br>"
                    f"RA: {obj['ra_deg']:.4f}° | Dec: {obj['dec_deg']:+.4f}°"
                )
            traces.append(go.Scatter3d(
                x=rx, y=ry, z=rz, mode="lines", name="IASC Sightlines",
                line=dict(color="#e879f9", width=2.0, dash="dot"), hoverinfo="skip",
            ))
            traces.append(go.Scatter3d(
                x=ix, y=iy, z=iz, mode="markers+text", name=f"IASC Astrometrica ({len(self.iasc_list)})",
                text=inames, textposition="top center", textfont=dict(size=10, color="#f0abfc"),
                customdata=ihover, hovertemplate="%{customdata}<extra></extra>",
                marker=dict(size=7.0, color="#e879f9", line=dict(width=1.5, color="#ffffff")),
            ))

        return traces

    def find_target(self, query: str) -> Tuple[Optional[str], Optional[dict], List[str]]:
        q = query.strip()
        if not q:
            return None, None, []
        ql = q.lower()

        iasc_hits = [o for o in self.iasc_list if ql in o["raw_desig"].lower() or ql in o["name"].lower()]
        if iasc_hits:
            exact = [o for o in iasc_hits if o["raw_desig"].lower() == ql]
            return "IASC", (exact[0] if exact else iasc_hits[0]), [o["raw_desig"] for o in iasc_hits[:10]]

        neocp_hits = [o for o in self.neocp_list if ql in o["raw_desig"].lower() or ql in o["name"].lower()]
        if neocp_hits:
            exact = [o for o in neocp_hits if o["raw_desig"].lower() == ql]
            return "NEOCP", (exact[0] if exact else neocp_hits[0]), [o["raw_desig"] for o in neocp_hits[:10]]

        df = self.df
        exact_mask = (
            (df["pdes"].str.lower() == ql) | (df["name"].str.lower() == ql)
            | (df["spkid"].str.lower() == ql) | (df["full_name"].str.lower() == ql)
        )
        if exact_mask.any():
            row = df[exact_mask].iloc[0].to_dict()
            return "NEO", row, [row["full_name"]]

        sub_mask = (
            df["full_name"].str.lower().str.contains(ql, regex=False)
            | df["pdes"].str.lower().str.contains(ql, regex=False)
            | df["name"].str.lower().str.contains(ql, regex=False)
        )
        sub_df = df[sub_mask]
        if len(sub_df) > 0:
            return "NEO", sub_df.iloc[0].to_dict(), sub_df["full_name"].head(10).tolist()

        live_obj = fetch_single_sbdb_fallback(q, self.now_jd, self.earth_pos, self.earth_vel)
        if live_obj:
            return "NEO", live_obj, [live_obj["full_name"]]
        return None, None, []

    def plot_3d_visual_snapshot(self, kind: Optional[str] = None, target: Optional[dict] = None, save_png: str = "neo_3d_map_overview.png"):
        """Guaranteed instant 2-panel 3D + Ecliptic visual representation of ALL objects."""
        df = self.df
        prov = df[(~df["is_confirmed"]) & (~df["is_pha"])]
        conf = df[df["is_confirmed"] & (~df["is_pha"])]
        pha = df[df["is_pha"]]
        total = len(df) + len(self.neocp_list) + len(self.iasc_list)

        fig = plt.figure(figsize=(16, 7), facecolor="#020617")
        ax3d = fig.add_subplot(121, projection="3d", facecolor="#020617")
        ax2d = fig.add_subplot(122, facecolor="#020617")

        # 3D Perspective View
        ax3d.scatter(prov["x"], prov["y"], prov["z"], s=0.6, c="#38bdf8", alpha=0.28, label=f"Provisional ({len(prov):,})")
        ax3d.scatter(conf["x"], conf["y"], conf["z"], s=1.4, c="#22c55e", alpha=0.55, label=f"Confirmed ({len(conf):,})")
        ax3d.scatter(pha["x"], pha["y"], pha["z"], s=3.0, c="#ef4444", alpha=0.75, label=f"PHAs ({len(pha):,})")
        ax3d.plot(self.earth_orbit[:, 0], self.earth_orbit[:, 1], self.earth_orbit[:, 2], c="#3b82f6", lw=1.8, label="Earth Orbit (1 AU)")
        ax3d.scatter([0], [0], [0], s=110, c="#fde047", edgecolors="#f97316", label="Sun")
        ax3d.scatter([self.earth_pos[0]], [self.earth_pos[1]], [self.earth_pos[2]], s=55, c="#2563eb", edgecolors="white", label="Earth")

        # 2D Top-Down Ecliptic View
        ax2d.scatter(prov["x"], prov["y"], s=0.6, c="#38bdf8", alpha=0.28)
        ax2d.scatter(conf["x"], conf["y"], s=1.4, c="#22c55e", alpha=0.55)
        ax2d.scatter(pha["x"], pha["y"], s=3.0, c="#ef4444", alpha=0.75)
        ax2d.plot(self.earth_orbit[:, 0], self.earth_orbit[:, 1], c="#3b82f6", lw=1.8)
        ax2d.scatter([0], [0], s=110, c="#fde047", edgecolors="#f97316", zorder=6)
        ax2d.scatter([self.earth_pos[0]], [self.earth_pos[1]], s=55, c="#2563eb", edgecolors="white", zorder=7)

        if self.neocp_list:
            np_pts = np.array([o["pos_au"] for o in self.neocp_list])
            ax3d.scatter(np_pts[:, 0], np_pts[:, 1], np_pts[:, 2], s=16, c="#facc15", marker="x", label=f"MPC NEOCP ({len(self.neocp_list)})")
            ax2d.scatter(np_pts[:, 0], np_pts[:, 1], s=18, c="#facc15", marker="x", zorder=8)

        if self.iasc_list:
            ip_pts = np.array([o["pos_au"] for o in self.iasc_list])
            ax3d.scatter(ip_pts[:, 0], ip_pts[:, 1], ip_pts[:, 2], s=32, c="#e879f9", edgecolors="white", label=f"IASC ({len(self.iasc_list)})")
            ax2d.scatter(ip_pts[:, 0], ip_pts[:, 1], s=36, c="#e879f9", edgecolors="white", zorder=9)

        lim = 2.8
        if target is not None:
            if kind == "NEO":
                pts, _, _ = generate_orbit_curve(target["a"], target["e"], target["i"], target["om"], target["w"], n_pts=240)
                ax3d.plot(pts[:, 0], pts[:, 1], pts[:, 2], c="#22d3ee", lw=2.2, label=f"★ {target['full_name']}")
                ax3d.scatter([target["x"]], [target["y"]], [target["z"]], s=80, c="#22d3ee", marker="D", edgecolors="white")
                ax2d.plot(pts[:, 0], pts[:, 1], c="#22d3ee", lw=2.2, zorder=10)
                ax2d.scatter([target["x"]], [target["y"]], s=80, c="#22d3ee", marker="D", edgecolors="white", zorder=11)
                lim = max(1.8, min(5.5, float(np.max(np.abs(pts))) * 1.15))
            else:
                p = target["pos_au"]
                col = "#e879f9" if kind == "IASC" else "#facc15"
                ax3d.scatter([p[0]], [p[1]], [p[2]], s=90, c=col, marker="D", edgecolors="white", label=f"★ {target['name']}")
                ax2d.scatter([p[0]], [p[1]], s=90, c=col, marker="D", edgecolors="white", zorder=11)

        ax3d.set_xlim(-lim, lim); ax3d.set_ylim(-lim, lim); ax3d.set_zlim(-lim * 0.6, lim * 0.6)
        ax3d.set_xlabel("X (AU)", color="#94a3b8"); ax3d.set_ylabel("Y (AU)", color="#94a3b8"); ax3d.set_zlabel("Z (AU)", color="#94a3b8")
        ax3d.set_title(f"3D Perspective Map — All {total:,} NEOs", color="#f8fafc", fontsize=12, pad=10)
        ax3d.tick_params(colors="#94a3b8", labelsize=8)
        for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
            pane = getattr(axis, "pane", None)
            if pane is not None:
                pane.set_facecolor("#0f172a")
                pane.set_edgecolor("#1e293b")
        ax3d.legend(loc="upper left", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", markerscale=1.4)

        ax2d.set_xlim(-lim, lim); ax2d.set_ylim(-lim, lim); ax2d.set_aspect("equal")
        ax2d.set_xlabel("Heliocentric Ecliptic X (AU)", color="#94a3b8")
        ax2d.set_ylabel("Heliocentric Ecliptic Y (AU)", color="#94a3b8")
        ax2d.set_title("Top-Down Ecliptic Plane (X–Y)", color="#f8fafc", fontsize=12, pad=10)
        ax2d.grid(color="#1e293b", linestyle="--", linewidth=0.6)
        ax2d.tick_params(colors="#94a3b8", labelsize=8)
        for spine in ax2d.spines.values():
            spine.set_color("#334155")

        plt.tight_layout()
        plt.savefig(save_png, dpi=150, facecolor="#020617", bbox_inches="tight")
        plt.show()

    def _format_telemetry_card(self, kind: str, target: dict, all_matches: List[str]) -> str:
        extra_note = ""
        if len(all_matches) > 1:
            extra_note = f"<div style='margin-top:6px;color:#94a3b8;font-size:12px;'>Other matches: {', '.join(all_matches[1:8])}</div>"
        if kind == "NEO":
            _, mineralogy = SPECTRAL_PALETTE.get(target["spec_key"], SPECTRAL_PALETTE["Unknown"])
            h_s = f"{target['H']:.2f}" if pd.notna(target.get("H")) else "N/A"
            v_s = f"{target['v_mag']:.2f}" if pd.notna(target.get("v_mag")) else "N/A"
            alb_s = f"{target['albedo']:.3f}" if pd.notna(target.get("albedo")) else "N/A"
            bv_s = f"{target['BV']:.2f}" if pd.notna(target.get("BV")) else "N/A"
            rot_s = f"{target['rot_per']:.2f} hr" if pd.notna(target.get("rot_per")) else "N/A"
            moid_s = f"{target['moid']:.5f} AU ({target['moid_ld']:.2f} LD)" if pd.notna(target.get("moid")) else "N/A"
            per_s = f"{target['per_y']:.2f} yr" if pd.notna(target.get("per_y")) else "N/A"
            dist_ld = target["delta_au"] * AU_TO_LD
            pha_tag = " <span style='background:#dc2626;color:white;padding:2px 6px;border-radius:4px;font-size:11px;'>⚠️ PHA</span>" if target.get("is_pha") else ""
            return f"""
            <div style="background:#0f172a;color:#e2e8f0;border:1px solid #22d3ee;border-radius:8px;padding:12px 16px;font-family:monospace;line-height:1.55;margin-bottom:10px;">
              <div style="font-size:15px;font-weight:bold;color:#22d3ee;">★ {target['full_name']}{pha_tag}
                <span style="color:#94a3b8;font-weight:normal;font-size:12px;"> — {target['status']} | Class: {target['class_code']} | Obs: {target.get('n_obs_used','N/A')}</span>
              </div>
              <div><b>[Spectrometry]</b> {target['spec_raw']} — {mineralogy}</div>
              <div><b>[Photometry]</b> H: {h_s} | Live V: {v_s} | Albedo: {alb_s} | B-V: {bv_s} | Rot: {rot_s} | Diam: {target['diam_km']:.3f} km</div>
              <div><b>[Astrometry]</b> RA: {target['ra_deg']:.5f}° ({deg_to_hms(target['ra_deg'])}) | Dec: {target['dec_deg']:+.5f}° ({deg_to_dms(target['dec_deg'])}) | Δ Earth: {target['delta_au']:.5f} AU ({dist_ld:.1f} LD)</div>
              <div><b>[Kinematics]</b> Orbital Speed: {target['orb_speed']:.2f} km/s | Earth-Relative Speed: {target['rel_speed']:.2f} km/s</div>
              <div><b>[3D Orbit]</b> a={target['a']:.4f} AU | e={target['e']:.4f} | i={target['i']:.2f}° | Ω={target['om']:.2f}° | ω={target['w']:.2f}° | q={target['q']:.3f} AU | Q={target['ad']:.3f} AU | Period: {per_s} | MOID: {moid_s}</div>
              {extra_note}
            </div>
            """
        if kind == "IASC":
            return f"""
            <div style="background:#0f172a;color:#e2e8f0;border:1px solid #e879f9;border-radius:8px;padding:12px 16px;font-family:monospace;line-height:1.55;margin-bottom:10px;">
              <div style="font-size:15px;font-weight:bold;color:#e879f9;">★ {target['name']} — Astrometrica: {target['file']} (Stn {target['stn']})</div>
              <div><b>[Photometry]</b> App Mag: {target['v_mag']} ({target['frames']} frames) | <b>[Sky Motion]</b> {target['sky_rate']:.3f} arcsec/min</div>
              <div><b>[Astrometry]</b> RA: {target['ra_deg']:.5f}° ({deg_to_hms(target['ra_deg'])}) | Dec: {target['dec_deg']:+.5f}° ({deg_to_dms(target['dec_deg'])})</div>
              {extra_note}
            </div>
            """
        return f"""
        <div style="background:#0f172a;color:#e2e8f0;border:1px solid #facc15;border-radius:8px;padding:12px 16px;font-family:monospace;line-height:1.55;margin-bottom:10px;">
          <div style="font-size:15px;font-weight:bold;color:#facc15;">★ {target['name']} — Unconfirmed MPC NEOCP (Score: {target['score']}%)</div>
          <div><b>[Photometry]</b> V: {target['v_mag']} | H: {target['H_mag']} | Obs: {target['n_obs']} | Arc: {target['arc']} d</div>
          <div><b>[Astrometry]</b> RA: {target['ra_deg']:.5f}° ({deg_to_hms(target['ra_deg'])}) | Dec: {target['dec_deg']:+.5f}° ({deg_to_dms(target['dec_deg'])})</div>
          {extra_note}
        </div>
        """

    def show_map(self, query: str = "", zoom_to_target: bool = True, show_static_3d: bool = True):
        """Render the full interactive 3D WebGL map (and optional static 3D visual overview) directly at cell level."""
        fig = go.Figure(data=list(self.base_traces))
        kind, target, all_matches = (None, None, [])
        axis_limit = 2.8
        title_suffix = ""

        if query.strip():
            kind, target, all_matches = self.find_target(query)
            if target is None:
                display(HTML(
                    f"<div style='background:#450a0a;color:#fecaca;border:1px solid #ef4444;"
                    f"border-radius:8px;padding:10px 14px;font-family:monospace;margin-bottom:10px;'>"
                    f"No match found for <b>'{query}'</b> in IASC reports, MPC NEOCP, or JPL SBDB.</div>"
                ))
            else:
                display(HTML(self._format_telemetry_card(kind, target, all_matches)))
                if kind == "NEO":
                    pos = np.array([target["x"], target["y"], target["z"]])
                    vel = np.array([target["vx"], target["vy"], target["vz"]])
                    pts, q_pt, Q_pt = generate_orbit_curve(
                        target["a"], target["e"], target["i"], target["om"], target["w"], n_pts=360
                    )
                    title_suffix = f" | Highlighted: ★ {target['full_name']}"
                    dist_ld = target["delta_au"] * AU_TO_LD

                    fig.add_trace(go.Scatter3d(
                        x=np.round(pts[:, 0], 4), y=np.round(pts[:, 1], 4), z=np.round(pts[:, 2], 4),
                        mode="lines", name=f"★ {target['full_name']} Exact Orbit",
                        line=dict(color="#22d3ee", width=5), hoverinfo="skip",
                    ))
                    fig.add_trace(go.Scatter3d(
                        x=[q_pt[0], Q_pt[0]], y=[q_pt[1], Q_pt[1]], z=[q_pt[2], Q_pt[2]],
                        mode="markers+text", name="Perihelion (q) & Aphelion (Q)",
                        text=[f"q ({target['q']:.2f} AU)", f"Q ({target['ad']:.2f} AU)"],
                        textposition="bottom center", textfont=dict(size=10, color="#67e8f9"),
                        marker=dict(size=5.5, color=["#fb7185", "#a78bfa"]),
                    ))
                    fig.add_trace(go.Scatter3d(
                        x=[self.earth_pos[0], pos[0]], y=[self.earth_pos[1], pos[1]], z=[self.earth_pos[2], pos[2]],
                        mode="lines", name=f"Earth Sightline ({target['delta_au']:.4f} AU / {dist_ld:.1f} LD)",
                        line=dict(color="#ffffff", width=2.5, dash="dash"), hoverinfo="skip",
                    ))
                    fig.add_trace(go.Scatter3d(
                        x=[pos[0]], y=[pos[1]], z=[pos[2]], mode="markers+text",
                        name=f"★ {target['full_name']} (Live)", text=[f"★ {target['full_name']}"],
                        textposition="top center", textfont=dict(size=13, color="#22d3ee"),
                        marker=dict(size=11, color="#22d3ee", symbol="diamond", line=dict(width=2.5, color="#ffffff")),
                        hovertemplate=(
                            f"<b>★ {target['full_name']}</b><br>"
                            f"RA: {target['ra_deg']:.4f}° | Dec: {target['dec_deg']:+.4f}°<br>"
                            f"Δ Earth: {target['delta_au']:.4f} AU ({dist_ld:.1f} LD)<br>"
                            f"Speed: {target['orb_speed']:.2f} km/s (Rel: {target['rel_speed']:.2f} km/s)<extra></extra>"
                        ),
                    ))
                    v_norm = float(np.linalg.norm(vel))
                    if v_norm > 0:
                        u = vel / v_norm
                        fig.add_trace(go.Cone(
                            x=[pos[0]], y=[pos[1]], z=[pos[2]], u=[u[0]], v=[u[1]], w=[u[2]],
                            sizemode="absolute", sizeref=0.14, anchor="tail",
                            showscale=False, colorscale=[[0, "#22d3ee"], [1, "#ffffff"]],
                            name=f"Velocity ({v_norm:.1f} km/s)", hoverinfo="skip",
                        ))
                    if zoom_to_target:
                        axis_limit = max(1.6, min(6.5, float(np.max(np.abs(pts))) * 1.15))
                else:
                    pos, ray = target["pos_au"], target["sightline"]
                    hl_color = "#e879f9" if kind == "IASC" else "#facc15"
                    title_suffix = f" | Highlighted: ★ {target['name']}"
                    fig.add_trace(go.Scatter3d(
                        x=ray[:, 0], y=ray[:, 1], z=ray[:, 2], mode="lines",
                        name=f"★ {target['name']} Sightline", line=dict(color=hl_color, width=5), hoverinfo="skip",
                    ))
                    fig.add_trace(go.Scatter3d(
                        x=[pos[0]], y=[pos[1]], z=[pos[2]], mode="markers+text",
                        name=f"★ {target['name']}", text=[f"★ {target['name']}"],
                        textposition="top center", textfont=dict(size=13, color=hl_color),
                        marker=dict(size=12, color=hl_color, symbol="diamond", line=dict(width=2.5, color="#ffffff")),
                    ))
                    if zoom_to_target:
                        axis_limit = 1.6

        axis_style = dict(
            backgroundcolor="#020617", gridcolor="#1e293b",
            zerolinecolor="#334155", color="#94a3b8", range=[-axis_limit, axis_limit]
        )
        total_count = len(self.df) + len(self.neocp_list) + len(self.iasc_list)
        fig.update_layout(
            height=780,
            title=dict(
                text=f"Interactive 3D Near-Earth Object Map — {total_count:,} Objects{title_suffix}",
                font=dict(color="#f8fafc", size=15),
            ),
            paper_bgcolor="#020617",
            font=dict(color="#e2e8f0"),
            scene=dict(
                xaxis=dict(title="Heliocentric Ecliptic X (AU)", **axis_style),
                yaxis=dict(title="Heliocentric Ecliptic Y (AU)", **axis_style),
                zaxis=dict(title="Heliocentric Ecliptic Z (AU)", **axis_style),
                aspectmode="cube",
                bgcolor="#020617",
            ),
            legend=dict(
                bgcolor="rgba(15,23,42,0.88)", bordercolor="#334155", borderwidth=1,
                itemsizing="constant"
            ),
            margin=dict(l=0, r=0, b=0, t=50),
        )

        # 1. Guaranteed instant 3D visual overview (PNG + inline plot)
        if show_static_3d:
            self.plot_3d_visual_snapshot(kind=kind, target=target)

        # 2. Full interactive 3D WebGL map rendered directly at cell level
        fig.show()

        out_html = "neo_3d_map_highlighted.html" if query.strip() else "full_neo_3d_map.html"
        fig.write_html(out_html, include_plotlyjs="cdn", auto_open=False)
        print(f"Saved interactive 3D map to '{out_html}' (and 3D overview image to 'neo_3d_map_overview.png').")


# ==============================================================================
# RUN: PROCESS ALL DATA & IMMEDIATELY DISPLAY THE FULL 3D VISUAL MAP
# ==============================================================================
explorer = NEOExplorer(iasc_report_paths=None)
asteroid_name = input("Enter the name or designation: ")
explorer.show_map(query=asteroid_name, show_static_3d=True)