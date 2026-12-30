#!/usr/bin/env python3
"""Export an NMN meteor event directory into a single self-contained JSON file.

Collects per-station time-resolved astrometric observations, station metadata,
fitted 3D trajectory, exponential speed/deceleration profile with formal
uncertainties, and (when present or requested) photometry, infrasound, and
dark-flight summaries into one self-documenting JSON document.
"""

import argparse
import configparser
import contextlib
import io
import json
import math
import pickle
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure local project modules are importable even when executed via symlink
_SCRIPT_PATH = Path(__file__).resolve()
_PROJECT_DIR = None
for _cand in (_SCRIPT_PATH.parent, *_SCRIPT_PATH.parents):
    if (_cand / 'bin').is_dir() and (_cand / 'server').is_dir():
        _PROJECT_DIR = _cand
        break
if _PROJECT_DIR is not None:
    for _p in (_PROJECT_DIR / 'bin', _PROJECT_DIR / 'src', _PROJECT_DIR):
        if _p.exists():
            _ps = str(_p)
            if _ps not in sys.path:
                sys.path.insert(0, _ps)

import fbspd_merge  # noqa: E402


def _import_metrack():
    """Import metrack lazily without letting its optional-dependency notice pollute stdout."""
    with contextlib.redirect_stdout(io.StringIO()):
        import metrack  # noqa: E402
    return metrack

SCHEMA_VERSION = '1.0'
DEFAULT_SOURCE = 'Norwegian Meteor Network (norskmeteornettverk.no)'


def _clean_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clean_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats to strict JSON types."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _unix_to_iso_utc(ts: float) -> str:
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.strftime('%Y-%m-%dT%H:%M:%S.') + f'{dt.microsecond // 1000:03d}Z'


def _infer_event_identity(event_dir: Path, obs_file: Optional[Path]) -> Dict[str, Any]:
    """Infer event ID and UTC timestamp from directory path or obs_*.txt filename."""
    event_id = None
    date_str = None
    time_str = None
    ts_unix = None

    m = re.search(r'(\d{8})[/\\](\d{6})', str(event_dir.resolve()))
    if m:
        d, t = m.group(1), m.group(2)
        event_id = f'{d}/{t}'
        date_str = f'{d[:4]}-{d[4:6]}-{d[6:8]}'
        time_str = f'{t[:2]}:{t[2:4]}:{t[4:6]}'
        try:
            dt = datetime.strptime(d + t, '%Y%m%d%H%M%S').replace(tzinfo=timezone.utc)
            ts_unix = dt.timestamp()
        except ValueError:
            pass

    if ts_unix is None and obs_file is not None:
        m2 = re.search(r'obs_(\d{4}-\d{2}-\d{2})_(\d{2}:\d{2}:\d{2})', obs_file.name)
        if m2:
            date_str, time_str = m2.group(1), m2.group(2)
            event_id = event_id or f'{date_str.replace("-", "")}/{time_str.replace(":", "")}'
            try:
                dt = datetime.strptime(f'{date_str} {time_str}', '%Y-%m-%d %H:%M:%S').replace(
                    tzinfo=timezone.utc
                )
                ts_unix = dt.timestamp()
            except ValueError:
                pass

    if event_id is None:
        event_id = event_dir.resolve().name

    location = None
    loc_path = event_dir / 'location.txt'
    if loc_path.is_file():
        text = loc_path.read_text(encoding='utf-8', errors='replace').strip()
        if text:
            location = text

    return {
        'id': event_id,
        'date_utc': date_str,
        'time_utc': time_str,
        'timestamp_unix': ts_unix,
        'location': location,
        'has_trajectory': not (event_dir / '.no_trajectory').exists(),
    }


def _find_event_obs_and_res(event_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    obs_files = sorted(event_dir.glob('obs_*.txt'))
    res_files = sorted(event_dir.glob('obs_*.res'))
    return (obs_files[0] if obs_files else None, res_files[0] if res_files else None)


def _parse_obs_txt_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse a 15-column metrack observation line."""
    words = line.split()
    if len(words) < 15 or words[0].startswith('#') or words[0] == 'borders':
        return None
    try:
        return {
            'lon_deg': float(words[0]),
            'lat_deg': float(words[1]),
            'start_az_deg': float(words[2]),
            'end_az_deg': float(words[3]),
            'start_alt_deg': float(words[4]),
            'end_alt_deg': float(words[5]),
            'duration_s': float(words[7]),
            'code': words[12],
            'start_timestamp_unix': float(words[13]),
            'elevation_m': float(words[14]),
        }
    except (ValueError, IndexError):
        return None


def _load_obs_txt(obs_path: Optional[Path]) -> Dict[str, List[Dict[str, Any]]]:
    """Return mapping station_code -> list of parsed metrack obs lines."""
    by_code: Dict[str, List[Dict[str, Any]]] = {}
    if obs_path is None or not obs_path.is_file():
        return by_code
    with obs_path.open('r', encoding='utf-8', errors='replace') as f:
        for line in f:
            parsed = _parse_obs_txt_line(line)
            if parsed is not None:
                by_code.setdefault(parsed['code'], []).append(parsed)
    return by_code


def _load_station_names() -> Dict[str, str]:
    """Load station display names from server/data/stations.json if available."""
    if _PROJECT_DIR is None:
        return {}
    st_path = _PROJECT_DIR / 'server' / 'data' / 'stations.json'
    if not st_path.is_file():
        return {}
    try:
        data = json.loads(st_path.read_text(encoding='utf-8'))
    except Exception:
        return {}
    names: Dict[str, str] = {}
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, dict) and v.get('name'):
                names[k.lower()] = str(v['name'])
            elif isinstance(v, str):
                names[k.lower()] = v
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                key = item.get('id') or item.get('code') or item.get('station')
                if key and item.get('name'):
                    names[str(key).lower()] = str(item['name'])
    return names


def _parse_centroid_file(path: Path) -> List[Dict[str, Any]]:
    """Parse centroid.txt or centroid2.txt into a list of per-frame dicts."""
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open('r', encoding='utf-8', errors='replace') as f:
        for line in f:
            if not line.strip() or line.startswith('#'):
                continue
            words = line.split()
            if len(words) < 8:
                continue
            try:
                idx = int(words[0])
                dt_s = float(words[1])
                alt = float(words[2])
                az = float(words[3])
                sig_or_bright = float(words[4])
                code = words[5]
                t_unix = fbspd_merge._parse_cen_epoch(words[6], words[7])
            except (ValueError, IndexError):
                continue
            rows.append({
                'index': idx,
                'dt_s': dt_s,
                'alt_deg': alt,
                'az_deg': az,
                'value': sig_or_bright,
                'code': code,
                't_unix': t_unix,
            })
    return rows


def _parse_light_file(path: Path) -> List[Dict[str, Optional[float]]]:
    rows: List[Dict[str, Optional[float]]] = []
    if not path.is_file():
        return rows
    with path.open('r', encoding='utf-8', errors='replace') as f:
        for line in f:
            words = line.split()
            if len(words) < 4 or words[0].startswith('#'):
                continue
            rows.append({
                'dt_s': _clean_float(words[0]),
                'brightness': _clean_float(words[1]),
                'size': _clean_float(words[2]),
                'frame_brightness': _clean_float(words[3]),
            })
    return rows


def _parse_pair_tokens(raw: str) -> List[Tuple[Optional[float], Optional[float]]]:
    out: List[Tuple[Optional[float], Optional[float]]] = []
    for tok in (raw or '').split():
        if ',' not in tok:
            out.append((None, None))
            continue
        a, b = tok.split(',', 1)
        out.append((_clean_float(a), _clean_float(b)))
    return out


def _parse_float_tokens(raw: str) -> List[Optional[float]]:
    return [_clean_float(tok) for tok in (raw or '').split()]


def _extract_camera_entry(
    cam_dir: Path,
    event_dir: Path,
    obs_by_code: Dict[str, List[Dict[str, Any]]],
    station_display_names: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    """Extract metadata and time-resolved observations from a station/cam directory."""
    event_txt = cam_dir / 'event.txt'
    cen_raw_path = cam_dir / 'centroid.txt'
    cen_proj_path = cam_dir / 'centroid2.txt'
    light_path = cam_dir / 'light.txt'

    if not any(p.is_file() for p in (event_txt, cen_raw_path, cen_proj_path)):
        return None

    rel_parts = cam_dir.relative_to(event_dir).parts
    station_dir = rel_parts[0] if len(rel_parts) >= 1 else cam_dir.parent.name
    camera_dir = rel_parts[1] if len(rel_parts) >= 2 else cam_dir.name

    cfg = configparser.ConfigParser()
    has_cfg = False
    if event_txt.is_file():
        try:
            cfg.read(event_txt, encoding='utf-8')
            has_cfg = True
        except Exception:
            has_cfg = False

    # Look for camera-level metrack observation line (*-YYYYMMDDHHMMSS.txt)
    cam_obs_line = None
    for cand in sorted(cam_dir.glob('*[0-9][0-9].txt')):
        if cand.name in ('event.txt', 'centroid.txt', 'centroid2.txt', 'light.txt', 'stderr.txt'):
            continue
        try:
            first_line = cand.read_text(encoding='utf-8', errors='replace').splitlines()
            for ln in first_line:
                parsed = _parse_obs_txt_line(ln)
                if parsed is not None:
                    cam_obs_line = parsed
                    break
            if cam_obs_line is not None:
                break
        except Exception:
            continue

    cen_raw = _parse_centroid_file(cen_raw_path)
    cen_proj = _parse_centroid_file(cen_proj_path)
    light_rows = _parse_light_file(light_path)

    code = ''
    if has_cfg:
        code = cfg.get('station', 'code', fallback='').strip()
    if not code and cam_obs_line is not None:
        code = cam_obs_line['code']
    if not code and cen_raw:
        code = cen_raw[0]['code']
    if not code and cen_proj:
        code = cen_proj[0]['code']
    if not code:
        code = station_dir.upper()[:3]

    event_obs_line = cam_obs_line
    if event_obs_line is None and code in obs_by_code and obs_by_code[code]:
        event_obs_line = obs_by_code[code][0]

    lat_deg = None
    lon_deg = None
    elev_m = None
    if has_cfg:
        lat_deg = _clean_float(
            cfg.get('astronomy', 'latitude', fallback=None)
            or cfg.get('station', 'latitude', fallback=None)
        )
        lon_deg = _clean_float(
            cfg.get('astronomy', 'longitude', fallback=None)
            or cfg.get('station', 'longitude', fallback=None)
        )
        elev_m = _clean_float(
            cfg.get('astronomy', 'elevation', fallback=None)
            or cfg.get('station', 'elevation', fallback=None)
        )
    if event_obs_line is not None:
        if lat_deg is None:
            lat_deg = event_obs_line['lat_deg']
        if lon_deg is None:
            lon_deg = event_obs_line['lon_deg']
        if elev_m is None:
            elev_m = event_obs_line['elevation_m']

    station_name = None
    if has_cfg:
        station_name = cfg.get('station', 'name', fallback='').strip() or None
    if not station_name:
        station_name = station_display_names.get(station_dir.lower()) or station_dir

    # Summary block
    summary: Dict[str, Any] = {}
    if has_cfg and cfg.has_section('summary'):
        sp = cfg.get('summary', 'startpos', fallback='').split()
        ep = cfg.get('summary', 'endpos', fallback='').split()
        if len(sp) >= 2:
            summary['start_az_deg'] = _clean_float(sp[0])
            summary['start_alt_deg'] = _clean_float(sp[1])
        if len(ep) >= 2:
            summary['end_az_deg'] = _clean_float(ep[0])
            summary['end_alt_deg'] = _clean_float(ep[1])
        dur = _clean_float(cfg.get('summary', 'duration', fallback=None))
        if dur is not None:
            summary['duration_s'] = dur
    if event_obs_line is not None:
        summary.setdefault('start_az_deg', event_obs_line['start_az_deg'])
        summary.setdefault('start_alt_deg', event_obs_line['start_alt_deg'])
        summary.setdefault('end_az_deg', event_obs_line['end_az_deg'])
        summary.setdefault('end_alt_deg', event_obs_line['end_alt_deg'])
        summary.setdefault('duration_s', event_obs_line['duration_s'])
        summary.setdefault('start_timestamp_unix', event_obs_line['start_timestamp_unix'])

    # Build projected lookup from centroid2.txt
    proj_by_idx = {r['index']: r for r in cen_proj}

    # Build time-resolved observations: prefer event.txt [trail], else centroid.txt / centroid2.txt
    observations: List[Dict[str, Any]] = []
    if has_cfg and cfg.has_section('trail'):
        ts_list = _parse_float_tokens(cfg.get('trail', 'timestamps', fallback=''))
        coords_list = _parse_pair_tokens(cfg.get('trail', 'coordinates', fallback=''))
        pos_list = _parse_pair_tokens(cfg.get('trail', 'positions', fallback=''))
        bright_list = _parse_float_tokens(cfg.get('trail', 'brightness', fallback=''))
        size_list = _parse_float_tokens(cfg.get('trail', 'size', fallback=''))
        fb_list = _parse_float_tokens(cfg.get('trail', 'frame_brightness', fallback=''))

        n = min(len(ts_list), len(coords_list))
        t0 = ts_list[0] if n > 0 and ts_list[0] is not None else None
        for i in range(n):
            t_unix = ts_list[i]
            az, alt = coords_list[i]
            obs_row: Dict[str, Any] = {
                'index': i,
                't_unix': t_unix,
                't_iso_utc': _unix_to_iso_utc(t_unix) if t_unix is not None else None,
                'dt_s': round(t_unix - t0, 6) if (t_unix is not None and t0 is not None) else None,
                'az_deg': az,
                'alt_deg': alt,
            }
            if i in proj_by_idx:
                obs_row['az_projected_deg'] = proj_by_idx[i]['az_deg']
                obs_row['alt_projected_deg'] = proj_by_idx[i]['alt_deg']
            if i < len(pos_list) and pos_list[i][0] is not None:
                obs_row['pixel_x'] = pos_list[i][0]
                obs_row['pixel_y'] = pos_list[i][1]
            if i < len(bright_list) and bright_list[i] is not None:
                obs_row['brightness'] = bright_list[i]
            elif i < len(light_rows) and light_rows[i]['brightness'] is not None:
                obs_row['brightness'] = light_rows[i]['brightness']
            if i < len(size_list) and size_list[i] is not None:
                obs_row['size'] = size_list[i]
            elif i < len(light_rows) and light_rows[i]['size'] is not None:
                obs_row['size'] = light_rows[i]['size']
            if i < len(fb_list) and fb_list[i] is not None:
                obs_row['frame_brightness'] = fb_list[i]
            elif i < len(light_rows) and light_rows[i]['frame_brightness'] is not None:
                obs_row['frame_brightness'] = light_rows[i]['frame_brightness']
            observations.append(obs_row)
    else:
        src_rows = cen_raw if cen_raw else cen_proj
        is_proj_only = not cen_raw and bool(cen_proj)
        for i, row in enumerate(src_rows):
            t_unix = row['t_unix']
            obs_row = {
                'index': row['index'],
                't_unix': t_unix,
                't_iso_utc': _unix_to_iso_utc(t_unix) if t_unix is not None else None,
                'dt_s': row['dt_s'],
                'az_deg': None if is_proj_only else row['az_deg'],
                'alt_deg': None if is_proj_only else row['alt_deg'],
            }
            if is_proj_only:
                obs_row['az_projected_deg'] = row['az_deg']
                obs_row['alt_projected_deg'] = row['alt_deg']
            elif row['index'] in proj_by_idx:
                obs_row['az_projected_deg'] = proj_by_idx[row['index']]['az_deg']
                obs_row['alt_projected_deg'] = proj_by_idx[row['index']]['alt_deg']
            if i < len(light_rows):
                if light_rows[i]['brightness'] is not None:
                    obs_row['brightness'] = light_rows[i]['brightness']
                if light_rows[i]['size'] is not None:
                    obs_row['size'] = light_rows[i]['size']
                if light_rows[i]['frame_brightness'] is not None:
                    obs_row['frame_brightness'] = light_rows[i]['frame_brightness']
            observations.append(obs_row)

    # Calibration / media file references (filenames only, no host paths)
    calibration: Dict[str, Any] = {}
    pto_files = sorted(cam_dir.glob('*.pto'))
    if pto_files:
        calibration['pto_files'] = [p.name for p in pto_files]
    vid_files = sorted(cam_dir.glob('*.mp4'))
    if vid_files:
        calibration['video_files'] = [p.name for p in vid_files]

    return {
        'station_dir': station_dir,
        'camera_dir': camera_dir,
        'cam_id': f'{station_dir}/{camera_dir}',
        'code': code,
        'name': station_name,
        'lat_deg': lat_deg,
        'lon_deg': lon_deg,
        'elevation_m': elev_m,
        'summary': summary,
        'calibration': calibration,
        'n_observations': len(observations),
        'observations': observations,
    }


def _load_pickle(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        with path.open('rb') as f:
            return pickle.load(f)
    except Exception:
        return None


def _speed_uncertainty_at_t(
    t: float, params: np.ndarray, pcov: Optional[np.ndarray], sigma_level: float = 1.0
) -> Optional[float]:
    """Propagate parameter covariance to 1-sigma speed uncertainty at time t."""
    if pcov is None:
        return None
    try:
        pcov_arr = np.asarray(pcov, dtype=float)
        if pcov_arr.shape != (4, 4) or not np.all(np.isfinite(pcov_arr)):
            return None
        _, a0, k, _ = [float(x) for x in params]
        if abs(k) < 1e-6:
            jac = np.array([1.0, t, 0.5 * a0 * (t ** 2), 0.0], dtype=float)
        else:
            ekt = math.exp(k * t)
            dv_da0 = (ekt - 1.0) / k
            dv_dk = a0 * (k * t * ekt - (ekt - 1.0)) / (k ** 2)
            jac = np.array([1.0, dv_da0, dv_dk, 0.0], dtype=float)
        var = float(jac @ pcov_arr @ jac)
        if not math.isfinite(var) or var < 0.0:
            return None
        return math.sqrt(var) * float(sigma_level)
    except Exception:
        return None


def _build_trajectory_section(
    res_file: Optional[Path],
    metrack_info: Any,
    metrack_plot_data: Optional[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Build the trajectory section and per-station fit diagnostics."""
    station_diag: Dict[str, Dict[str, Any]] = {}
    traj: Dict[str, Any] = {}

    if res_file is not None and res_file.is_file():
        try:
            resdat = fbspd_merge.readres(str(res_file))
            if resdat.ndata >= 2:
                p_start = fbspd_merge.lonlat2xyz(
                    float(resdat.long1[0]), float(resdat.lat1[0]), float(resdat.height[0])
                )
                p_end = fbspd_merge.lonlat2xyz(
                    float(resdat.long1[1]), float(resdat.lat1[1]), float(resdat.height[1])
                )
                traj['start'] = {
                    'lat_deg': _clean_float(resdat.lat1[0]),
                    'lon_deg': _clean_float(resdat.long1[0]),
                    'altitude_km': _clean_float(resdat.height[0]),
                }
                traj['end'] = {
                    'lat_deg': _clean_float(resdat.lat1[1]),
                    'lon_deg': _clean_float(resdat.long1[1]),
                    'altitude_km': _clean_float(resdat.height[1]),
                }
                traj['length_km'] = _clean_float(np.linalg.norm(p_end - p_start))

                # Also parse raw .res lines for optional 7th column (site elevation in km)
                crossings = []
                with res_file.open('r', encoding='utf-8', errors='replace') as f:
                    raw_lines = [
                        ln.split() for ln in f if ln.strip() and not ln.startswith('#')
                    ]
                for ln in raw_lines[2:]:
                    if len(ln) < 6:
                        continue
                    elev_km = _clean_float(ln[6]) if len(ln) >= 7 else None
                    crossings.append({
                        'station': ln[5],
                        'site_lon_deg': _clean_float(ln[0]),
                        'site_lat_deg': _clean_float(ln[1]),
                        'site_elevation_m': elev_km * 1000.0 if elev_km is not None else None,
                        'cross_lon_deg': _clean_float(ln[2]),
                        'cross_lat_deg': _clean_float(ln[3]),
                        'cross_altitude_km': _clean_float(ln[4]),
                    })
                traj['station_crossings'] = crossings
        except Exception:
            pass

    if metrack_info is not None:
        traj['ground_track_km'] = _clean_float(getattr(metrack_info, 'ground_track', None))
        traj['course_deg'] = _clean_float(getattr(metrack_info, 'course', None))
        traj['incidence_deg'] = _clean_float(getattr(metrack_info, 'incidence', None))
        traj['error_km'] = _clean_float(getattr(metrack_info, 'error', None))
        traj['fit_quality'] = _clean_float(getattr(metrack_info, 'fit_quality', None))
        traj['mean_airspeed_km_s'] = _clean_float(getattr(metrack_info, 'speed', None))
        inliers = getattr(metrack_info, 'inlier_stations', None)
        if inliers:
            traj['inlier_stations'] = [str(s) for s in inliers]
        traj['radiant'] = {
            'ra_deg': _clean_float(getattr(metrack_info, 'radiant_ra', None)),
            'dec_deg': _clean_float(getattr(metrack_info, 'radiant_dec', None)),
            'ecliptic_lon_deg': _clean_float(getattr(metrack_info, 'radiant_ecllong', None)),
            'ecliptic_lat_deg': _clean_float(getattr(metrack_info, 'radiant_ecllat', None)),
            'shower': getattr(metrack_info, 'shower', None) or None,
        }

    if isinstance(metrack_plot_data, dict):
        full_obs = metrack_plot_data.get('full_obs_data') or {}
        names = full_obs.get('names') or []
        inlier_set = set(metrack_plot_data.get('inlier_indices') or [])
        residuals = metrack_plot_data.get('spatial_residuals')
        for idx, code in enumerate(names):
            res_km = None
            if residuals is not None and idx < len(residuals):
                res_km = _clean_float(residuals[idx])
            station_diag[str(code)] = {
                'inlier': idx in inlier_set,
                'spatial_residual_km': res_km,
            }

        # Populate start/end from plot_data if .res was absent
        if 'start' not in traj and metrack_plot_data.get('track_start') is not None:
            s_lon, s_lat, s_h = fbspd_merge.xyz2lonlat(
                np.asarray(metrack_plot_data['track_start'], dtype=float)
            )
            e_lon, e_lat, e_h = fbspd_merge.xyz2lonlat(
                np.asarray(metrack_plot_data['track_end'], dtype=float)
            )
            traj['start'] = {
                'lat_deg': _clean_float(s_lat),
                'lon_deg': _clean_float(s_lon),
                'altitude_km': _clean_float(s_h),
            }
            traj['end'] = {
                'lat_deg': _clean_float(e_lat),
                'lon_deg': _clean_float(e_lon),
                'altitude_km': _clean_float(e_h),
            }
            traj['length_km'] = _clean_float(
                np.linalg.norm(
                    np.asarray(metrack_plot_data['track_end'], dtype=float)
                    - np.asarray(metrack_plot_data['track_start'], dtype=float)
                )
            )

    return (traj if traj else None), station_diag


def _build_kinematics_section(
    res_file: Optional[Path],
    fbspd_results: Optional[Dict[str, Any]],
    fbspd_plot_data: Optional[Dict[str, Any]],
    sample_dt: float = 0.1,
) -> Optional[Dict[str, Any]]:
    """Build time-resolved 3D kinematics and deceleration fit with uncertainties."""
    if not isinstance(fbspd_plot_data, dict):
        return None
    final_params = fbspd_plot_data.get('final_params')
    merged = fbspd_plot_data.get('final_merged_data')
    if final_params is None or not isinstance(merged, dict):
        return None

    params = np.asarray(final_params, dtype=float)
    if params.size != 4 or not np.all(np.isfinite(params)):
        return None

    pcov = fbspd_plot_data.get('pcov')
    pcov_arr = None
    param_std = None
    if pcov is not None:
        try:
            cand = np.asarray(pcov, dtype=float)
            if cand.shape == (4, 4) and np.all(np.isfinite(cand)):
                pcov_arr = cand
                diag = np.diag(cand)
                param_std = {
                    'v0_km_s': _clean_float(math.sqrt(diag[0])) if diag[0] >= 0 else None,
                    'a0_km_s2': _clean_float(math.sqrt(diag[1])) if diag[1] >= 0 else None,
                    'k_1_s': _clean_float(math.sqrt(diag[2])) if diag[2] >= 0 else None,
                    'p0_km': _clean_float(math.sqrt(diag[3])) if diag[3] >= 0 else None,
                }
        except Exception:
            pcov_arr = None

    reltime = np.asarray(merged.get('reltime', []), dtype=float)
    pos = np.asarray(merged.get('pos', []), dtype=float)
    sig = np.asarray(merged.get('sig', []), dtype=float)
    refrac = np.asarray(merged.get('refraction_deg', np.zeros_like(reltime)), dtype=float)
    station_ids = np.asarray(
        fbspd_plot_data.get('station_id_array', np.full(reltime.shape, -1)), dtype=int
    )
    sigma_level = float(fbspd_plot_data.get('sigma_level', 1.0))

    # Track unit vector for mapping along-track position s (km) -> 3D (lat, lon, alt_km)
    path_p1 = None
    path_vec_norm = None
    if res_file is not None and res_file.is_file():
        try:
            resdat = fbspd_merge.readres(str(res_file))
            if resdat.ndata >= 2:
                p1 = fbspd_merge.lonlat2xyz(
                    float(resdat.long1[0]), float(resdat.lat1[0]), float(resdat.height[0])
                )
                p2 = fbspd_merge.lonlat2xyz(
                    float(resdat.long1[1]), float(resdat.lat1[1]), float(resdat.height[1])
                )
                norm = float(np.linalg.norm(p2 - p1))
                if norm > 0:
                    path_p1 = p1
                    path_vec_norm = (p2 - p1) / norm
        except Exception:
            pass

    def _s_to_llh(s_km: float) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        if path_p1 is None or path_vec_norm is None or not math.isfinite(s_km):
            return None, None, None
        lon, lat, h = fbspd_merge.xyz2lonlat(path_p1 + s_km * path_vec_norm)
        return _clean_float(lat), _clean_float(lon), _clean_float(h)

    points = []
    for i in range(reltime.size):
        t_val = float(reltime[i])
        s_obs = float(pos[i])
        s_fit = float(fbspd_merge.expfunc(t_val, *params))
        v_fit = float(fbspd_merge.expfunc_1stder(t_val, *params))
        a_fit = float(fbspd_merge.expfunc_2ndder(t_val, *params))
        lat_obs, lon_obs, alt_obs = _s_to_llh(s_obs)
        points.append({
            't_rel_s': _clean_float(t_val),
            'along_track_km': _clean_float(s_obs),
            'along_track_sigma_km': _clean_float(sig[i]) if i < sig.size else None,
            'along_track_fit_km': _clean_float(s_fit),
            'along_track_residual_km': _clean_float(s_obs - s_fit),
            'lat_deg': lat_obs,
            'lon_deg': lon_obs,
            'altitude_km': alt_obs,
            'speed_fit_km_s': _clean_float(v_fit),
            'speed_sigma_km_s': _clean_float(
                _speed_uncertainty_at_t(t_val, params, pcov_arr, sigma_level)
            ),
            'accel_fit_km_s2': _clean_float(a_fit),
            'refraction_deg': _clean_float(refrac[i]) if i < refrac.size else None,
            'station_fragment_id': int(station_ids[i]) if i < station_ids.size else None,
        })

    # Uniformly sampled time-resolved 3D trajectory along the fitted model
    sampled_track = []
    duration_s = float(reltime[-1] - reltime[0]) if reltime.size >= 2 else 0.0
    if reltime.size >= 2 and sample_dt > 0:
        t_start, t_end = float(reltime[0]), float(reltime[-1])
        n_steps = max(2, int(math.ceil((t_end - t_start) / sample_dt)) + 1)
        t_grid = np.linspace(t_start, t_end, min(n_steps, 2000))
        for t_val in t_grid:
            t_f = float(t_val)
            s_fit = float(fbspd_merge.expfunc(t_f, *params))
            v_fit = float(fbspd_merge.expfunc_1stder(t_f, *params))
            a_fit = float(fbspd_merge.expfunc_2ndder(t_f, *params))
            lat_f, lon_f, alt_f = _s_to_llh(s_fit)
            sampled_track.append({
                't_rel_s': _clean_float(t_f),
                'along_track_km': _clean_float(s_fit),
                'lat_deg': lat_f,
                'lon_deg': lon_f,
                'altitude_km': alt_f,
                'speed_km_s': _clean_float(v_fit),
                'speed_sigma_km_s': _clean_float(
                    _speed_uncertainty_at_t(t_f, params, pcov_arr, sigma_level)
                ),
                'accel_km_s2': _clean_float(a_fit),
            })

    v0 = float(fbspd_merge.expfunc_1stder(0.0, *params))
    v_end = (
        float(fbspd_merge.expfunc_1stder(float(reltime[-1]), *params))
        if reltime.size > 0
        else None
    )
    v0_unc = None
    if isinstance(fbspd_results, dict):
        v0_unc = _clean_float(fbspd_results.get('initial_speed_uncertainty'))
    if v0_unc is None:
        v0_unc = _speed_uncertainty_at_t(0.0, params, pcov_arr, sigma_level)

    station_errors = []
    for err in fbspd_plot_data.get('station_error_details') or []:
        station_errors.append({
            'name': err.get('name'),
            'source_name': err.get('source_name'),
            'mse_km2': _clean_float(err.get('mse')),
            'n_points': _clean_int(err.get('n_points')),
        })

    return {
        'model': 'exponential_deceleration',
        'model_formula': 's(t) = p0 + (v0 - a0/k)*t + (a0/k^2)*(exp(k*t) - 1)',
        'n_points': _clean_int(fbspd_plot_data.get('n_ok', reltime.size)),
        'sigma_level': _clean_float(sigma_level),
        'refraction_enabled': bool(fbspd_plot_data.get('refraction_enabled', True)),
        'duration_s': _clean_float(duration_s),
        'initial_speed_km_s': _clean_float(v0),
        'initial_speed_uncertainty_km_s': _clean_float(v0_unc),
        'terminal_speed_km_s': _clean_float(v_end),
        'params': {
            'v0_km_s': _clean_float(params[0]),
            'a0_km_s2': _clean_float(params[1]),
            'k_1_s': _clean_float(params[2]),
            'p0_km': _clean_float(params[3]),
        },
        'param_std': param_std,
        'param_covariance': _sanitize_json(pcov_arr) if pcov_arr is not None else None,
        'station_fit_errors': station_errors,
        'points': points,
        'sampled_track': sampled_track,
    }


def _load_optional_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def export_event(
    event_dir: Path,
    *,
    include_photometry: bool = False,
    refit: bool = False,
    station_filter: Optional[List[str]] = None,
    license_text: Optional[str] = None,
    sample_dt: float = 0.1,
) -> Dict[str, Any]:
    """Collect all available observations and derived products for an NMN event."""
    event_dir = Path(event_dir).resolve()
    if not event_dir.is_dir():
        raise FileNotFoundError(f'Event directory not found: {event_dir}')

    obs_file, res_file = _find_event_obs_and_res(event_dir)
    event_meta = _infer_event_identity(event_dir, obs_file)
    obs_by_code = _load_obs_txt(obs_file)
    station_display_names = _load_station_names()

    # Load cached fit pickles if present
    metrack_info = None
    metrack_plot_data = None
    metrack_pkl_path = event_dir / '_metrack_plot_data.pkl'
    if metrack_pkl_path.is_file():
        _import_metrack()
        metrack_pkl = _load_pickle(metrack_pkl_path)
        if isinstance(metrack_pkl, tuple) and len(metrack_pkl) == 2:
            metrack_info, metrack_plot_data = metrack_pkl

    fbspd_results = None
    fbspd_plot_data = None
    fbspd_pkl = _load_pickle(event_dir / '_fbspd_plot_data.pkl')
    if isinstance(fbspd_pkl, tuple) and len(fbspd_pkl) == 2:
        fbspd_results, fbspd_plot_data = fbspd_pkl

    # Optional on-the-fly refit when pickles are missing
    if refit and metrack_plot_data is None and obs_file is not None:
        try:
            metrack_mod = _import_metrack()
            with contextlib.redirect_stdout(sys.stderr):
                metrack_info, metrack_plot_data = metrack_mod.calculate_trajectory(
                    str(obs_file),
                    timestamp=event_meta['timestamp_unix'],
                    optimize=True,
                    use_ransac=True,
                )
        except Exception:
            pass

    if refit and fbspd_plot_data is None and res_file is not None and obs_file is not None:
        cennames = sorted(str(p) for p in event_dir.glob('*/*/centroid2.txt'))
        if not cennames:
            cennames = sorted(str(p) for p in event_dir.glob('*/*/centroid.txt'))
        if cennames:
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    fbspd_results, fbspd_plot_data = fbspd_merge.calculate_speed_profile(
                        str(res_file), cennames, str(obs_file)
                    )
            except Exception:
                pass

    trajectory, station_diag = _build_trajectory_section(
        res_file, metrack_info, metrack_plot_data
    )
    kinematics = _build_kinematics_section(
        res_file, fbspd_results, fbspd_plot_data, sample_dt=sample_dt
    )

    # Collect per-camera directories (<station>/<cam>/)
    cam_dirs: List[Path] = []
    for st_dir in sorted(event_dir.iterdir()):
        if not st_dir.is_dir() or st_dir.name.startswith('.'):
            continue
        for cam_dir in sorted(st_dir.iterdir()):
            if cam_dir.is_dir() and not cam_dir.name.startswith('.'):
                cam_dirs.append(cam_dir)

    allowed_codes = {c.strip().upper() for c in station_filter} if station_filter else None

    stations: List[Dict[str, Any]] = []
    for cam_dir in cam_dirs:
        entry = _extract_camera_entry(cam_dir, event_dir, obs_by_code, station_display_names)
        if entry is None:
            continue
        if allowed_codes is not None and entry['code'].upper() not in allowed_codes:
            continue
        diag = station_diag.get(entry['code'])
        if diag is not None:
            entry['inlier'] = diag['inlier']
            entry['spatial_residual_km'] = diag['spatial_residual_km']
        stations.append(entry)

    # Optional star-calibrated photometry
    photometry_section = None
    if include_photometry:
        try:
            import photometry

            resdat = fbspd_merge.readres(str(res_file)) if (res_file and res_file.is_file()) else None
            phot = photometry.event_photometry(
                event_dir,
                resdat=resdat,
                plot_data=fbspd_plot_data,
                timestamp=event_meta['timestamp_unix'],
            )
            if phot:
                photometry_section = {
                    'm_phot_kg': _clean_float(phot.get('m_phot_kg')),
                    'n_cams': _clean_int(phot.get('n_cams')),
                    'per_cam': _sanitize_json(phot.get('per_cam') or []),
                }
                # Attach per-camera photometry summary onto matching station entries
                per_cam_map = {
                    str(c.get('cam')): c for c in (phot.get('per_cam') or []) if isinstance(c, dict)
                }
                for st in stations:
                    pc = per_cam_map.get(st['cam_id'])
                    if pc:
                        st['photometry'] = {
                            'zero_point_mag': _clean_float(pc.get('zp')),
                            'n_stars': _clean_int(pc.get('n_stars')),
                            'scatter_mag': _clean_float(pc.get('scatter_mag')),
                            'mass_source': pc.get('mass_source'),
                            'm_phot_kg': _clean_float(pc.get('m_phot_kg')),
                            'apparent_mag': _sanitize_json(pc.get('m_app')),
                        }
        except Exception as e:
            photometry_section = {'error': str(e)}

    infrasound = _load_optional_json(event_dir / 'infra_fit.json')
    darkflight = _load_optional_json(event_dir / 'darkflight.json')

    refraction_in_fit = (
        bool(kinematics['refraction_enabled'])
        if kinematics is not None
        else True
    )

    conventions: Dict[str, Any] = {
        'coordinates': 'WGS84 geographic (lat_deg, lon_deg, elevation_m / altitude_km)',
        'angles': (
            'Apparent (refraction-included) topocentric azimuth (deg, N=0 E=90) '
            'and altitude (deg above horizon) from star-calibrated PTO camera models.'
        ),
        'timing': (
            'UTC Unix timestamps (seconds since 1970-01-01T00:00:00Z). '
            'Station clocks are NTP-synchronized (not GPS-PPS); small inter-station '
            'clock offsets can occur and are solved as free parameters during velocity merging.'
        ),
        'refraction_in_fit': refraction_in_fit,
        'brightness': (
            'Relative camera luma from event.txt/light.txt (uncalibrated; bright '
            'fireballs may saturate). Star-calibrated apparent magnitudes are included '
            'only when photometry is present.'
        ),
    }
    if license_text:
        conventions['license'] = license_text

    doc: Dict[str, Any] = {
        'schema_version': SCHEMA_VERSION,
        'generated_utc': datetime.now(tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'source': DEFAULT_SOURCE,
        'event': event_meta,
        'conventions': conventions,
        'stations': stations,
        'trajectory': trajectory,
        'kinematics': kinematics,
    }
    if photometry_section is not None:
        doc['photometry'] = photometry_section
    if infrasound is not None:
        doc['infrasound'] = infrasound
    if darkflight is not None:
        doc['darkflight'] = darkflight

    return _sanitize_json(doc)


def _default_output_filename(event_meta: Dict[str, Any]) -> str:
    ev_id = str(event_meta.get('id') or 'event').replace('/', '_').replace('\\', '_')
    return f'nmn_{ev_id}.json'


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='Export one or more NMN meteor event directories into self-contained JSON files.'
    )
    parser.add_argument(
        'event_dirs',
        nargs='+',
        help='Path(s) to NMN event directories (e.g. .../meteor/20261125/201951).',
    )
    parser.add_argument(
        '-o', '--output',
        default=None,
        help="Output JSON path (single event only; use '-' for stdout).",
    )
    parser.add_argument(
        '--output-dir',
        default=None,
        help='Directory to write exported nmn_<event_id>.json files when exporting multiple events.',
    )
    parser.add_argument(
        '--photometry',
        action='store_true',
        help='Run star-calibrated photometry (photometry.py) and include apparent magnitudes.',
    )
    parser.add_argument(
        '--refit',
        action='store_true',
        help='Run metrack/fbspd_merge on the fly when cached _*_plot_data.pkl files are absent.',
    )
    parser.add_argument(
        '--stations',
        nargs='+',
        default=None,
        help='Only include observations from the specified station codes (e.g. --stations GAU OSL).',
    )
    parser.add_argument(
        '--license',
        default=None,
        help='Optional license / data-use note to embed in conventions.license.',
    )
    parser.add_argument(
        '--sample-dt',
        type=float,
        default=0.1,
        help='Time step in seconds for kinematics.sampled_track (default: 0.1).',
    )
    parser.add_argument(
        '--compact',
        action='store_true',
        help='Write compact JSON without indentation.',
    )

    args = parser.parse_args(argv)

    if args.output and len(args.event_dirs) > 1:
        parser.error('--output can only be used with a single event directory; use --output-dir for multiple events.')

    indent = None if args.compact else 2
    out_dir = Path(args.output_dir).resolve() if args.output_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for raw_dir in args.event_dirs:
        ev_dir = Path(raw_dir)
        doc = export_event(
            ev_dir,
            include_photometry=args.photometry,
            refit=args.refit,
            station_filter=args.stations,
            license_text=args.license,
            sample_dt=args.sample_dt,
        )
        payload = json.dumps(doc, indent=indent, allow_nan=False, ensure_ascii=False) + '\n'

        if args.output == '-':
            sys.stdout.write(payload)
        elif args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload, encoding='utf-8')
            print(f'Wrote {out_path}')
        elif out_dir is not None:
            out_path = out_dir / _default_output_filename(doc['event'])
            out_path.write_text(payload, encoding='utf-8')
            print(f'Wrote {out_path}')
        else:
            out_path = ev_dir / _default_output_filename(doc['event'])
            out_path.write_text(payload, encoding='utf-8')
            print(f'Wrote {out_path}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
