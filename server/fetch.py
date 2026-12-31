#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fetches and processes meteor observation data for the Norsk Meteornettverk. (Multilingual Version)

This script performs the following actions for each supported language:
1.  Fetches event data from a remote station using rsync.
2.  Processes the raw data to calculate trajectory, orbit, and other metrics.
3.  Generates scientific plots and summary images (SVG to JPG) with translated text.
4.  Produces language-specific HTML and KML reports for web presentation.
5.  Optionally posts a notification to social media.
Usage:
    python3 fetch.py <station_name> <ssh_port> <remote_dir>
    python3 fetch.py <local_event_directory> [--fast] [--all] [--origcen]
"""

import shlex
import argparse
import atexit
import configparser
import datetime
import errno
import fcntl
import glob
import html
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Set umask to ensure files are created group-writable (0o664) and directories group-accessible (0o775)
# This allows www-data to modify files created by steinar when they share the same group
os.umask(0o002)

# SPICE kernel file lock path - used for cross-process synchronization
SPICE_LOCK_FILE = Path('/tmp/nmn_spice.lock')

# Ensure local project modules are importable even when this script is executed via symlink
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _SCRIPT_DIR.parent
_BIN_DIR = _PROJECT_DIR / 'bin'
_SRC_DIR = _PROJECT_DIR / 'src'
for _p in (_BIN_DIR, _SRC_DIR, _PROJECT_DIR):
    if _p.exists():
        sys.path.insert(0, str(_p))

# Third-party library imports
import numpy as np
import pytz
from dateutil.tz import tzlocal

# Use a non-interactive backend for matplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import cairosvg
    from PIL import Image, ImageOps
    LIBS_AVAILABLE = True
except ImportError:
    LIBS_AVAILABLE = False
    logging.warning("Libs cairosvg or Pillow not found. SVG conversion will be skipped.")

# Local script imports from the same project
from fb2kml import fb2kml
from fbspd_merge import readres, calculate_speed_profile, generate_speed_plots
from metrack import calculate_trajectory, generate_plots as generate_metrack_plots, write_res_file, _is_implausible_info
from orbit import calc_azalt, orbit
import reverse_geocode

try:
    import windprofile
    WINDPROFILE_AVAILABLE = True
except ImportError:
    logging.warning("Module 'windprofile.py' not found. Wind profile generation will be skipped.")
    WINDPROFILE_AVAILABLE = False

try:
    import darkflight
    DARKFLIGHT_AVAILABLE = True
except ImportError:
    logging.warning("Module 'darkflight.py' not found. Dark flight will be skipped.")
    DARKFLIGHT_AVAILABLE = False

try:
    import export_event
    EXPORT_EVENT_AVAILABLE = True
except ImportError:
    logging.warning("Module 'export_event.py' not found. Event JSON export will be skipped.")
    EXPORT_EVENT_AVAILABLE = False


def _update_month_json_caches(event_dir: Path, json_filename: str):
    """Add a newly exported JSON filename to existing month cache files."""
    try:
        date_dir = event_dir.parent.name
        if not re.fullmatch(r'\d{8}', date_dir):
            return
        month_key = f'{date_dir[:4]}-{date_dir[4:6]}'
        event_key = f'{date_dir}/{event_dir.name}'
        meteor_dir = event_dir.parent.parent
        cache_files = sorted(meteor_dir.glob(f'month-{month_key}-*.json'))
        if not cache_files:
            return

        lock_path = meteor_dir / f'.month-{month_key}-cache.lock'
        with open(lock_path, 'a', encoding='utf-8') as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            for cache_path in cache_files:
                try:
                    events = json.loads(cache_path.read_text(encoding='utf-8'))
                except Exception:
                    continue
                if not isinstance(events, list):
                    continue
                changed = False
                for rec in events:
                    if not isinstance(rec, dict):
                        continue
                    if rec.get('d') == event_key and rec.get('j') != json_filename:
                        rec['j'] = json_filename
                        changed = True
                if not changed:
                    continue
                tmp_path = cache_path.with_name(f'{cache_path.name}.{os.getpid()}.tmp')
                tmp_path.write_text(
                    json.dumps(events, separators=(',', ':'), ensure_ascii=False),
                    encoding='utf-8',
                )
                os.replace(tmp_path, cache_path)
    except Exception as e:
        logging.warning(f"Failed to update month JSON caches for {event_dir}: {e}")


def _export_event_json(event_dir: Path):
    """Write the self-contained event JSON file for event_dir (best-effort)."""
    if not EXPORT_EVENT_AVAILABLE:
        return
    try:
        doc = export_event.export_event(event_dir)
        out_path = event_dir / export_event._default_output_filename(doc['event'])
        tmp_path = out_path.with_suffix('.json.tmp')
        tmp_path.write_text(
            json.dumps(doc, indent=2, allow_nan=False, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )
        os.replace(tmp_path, out_path)
        _update_month_json_caches(event_dir, out_path.name)
        logging.info(f"Exported event JSON: {out_path}")
    except Exception as e:
        logging.warning(f"Failed to export event JSON for {event_dir}: {e}")


def _collect_infra_sites(event_dir: Path):
    sites = []
    try:
        for p in sorted(event_dir.glob('*/cam*/infra.txt')):
            try:
                cfg = configparser.ConfigParser()
                cfg.read(p)
                if not cfg.has_section('arrival') or not cfg.has_option('arrival', 'time'):
                    continue
                station = cfg.get('station', 'name', fallback=p.parent.parent.name)
                code = cfg.get('station', 'code', fallback=str(station)[:3].upper()).strip()
                lat = cfg.getfloat('station', 'latitude', fallback=None)
                lon = cfg.getfloat('station', 'longitude', fallback=None)
                elev_m = cfg.getfloat('station', 'elevation', fallback=0.0)
                if lat is None or lon is None:
                    continue
                sites.append({'code': code, 'station': station, 'lat': float(lat), 'lon': float(lon), 'elev_m': float(elev_m)})
            except Exception:
                continue
    except Exception:
        return []

    # Deduplicate by code
    uniq = {}
    for s in sites:
        c = str(s.get('code') or '').strip()
        if c and c not in uniq:
            uniq[c] = s
    return list(uniq.values())


def _fetch_infra_wind_profiles(event_dir: Path, event_timestamp: float):
    if not WINDPROFILE_AVAILABLE:
        return
    try:
        sites = _collect_infra_sites(event_dir)
        if not sites:
            return
        for s in sites:
            try:
                code = str(s.get('code') or '').strip() or 'XXX'
                out_csv = event_dir / f"wind_profile_{code}.csv"
                if out_csv.exists() and out_csv.stat().st_size > 50:
                    continue
                ok, matched_time = windprofile.get_wind_profile(
                    float(s['lat']),
                    float(s['lon']),
                    float(event_timestamp),
                    str(out_csv),
                )
                if ok:
                    logging.info(f"Fetched wind profile for infrasound site {code} ({matched_time}) -> {out_csv}")
                else:
                    logging.info(f"No wind profile available for infrasound site {code}")
            except Exception as e:
                logging.warning(f"Failed to fetch wind profile for infrasound site {s.get('code')}: {e}")
    except Exception:
        return


def _pick_infra_fit_for_mapping(infra_fit: dict, min_elev_km: float = 5.0, max_elev_km: float = 80.0):
    try:
        if not infra_fit or 'lat' not in infra_fit or 'lon' not in infra_fit:
            return None, None

        def _in_range(d: dict) -> bool:
            try:
                elev_km = float(d.get('elev_m', 0.0)) / 1000.0
                return bool(min_elev_km <= elev_km <= max_elev_km)
            except Exception:
                return False

        if _in_range(infra_fit):
            return infra_fit, 'primary'

        base = infra_fit.get('base_solution') if isinstance(infra_fit.get('base_solution'), dict) else None
        refined = infra_fit.get('refined_solution') if isinstance(infra_fit.get('refined_solution'), dict) else None

        fallback = None
        reason = None
        if base and _in_range(base):
            fallback = base
            reason = 'base_solution'
        elif refined and _in_range(refined):
            fallback = refined
            reason = 'refined_solution'

        if fallback is None:
            return None, None

        out = dict(infra_fit)
        for k in ('lat', 'lon', 'elev_m', 't0_unix'):
            if k in fallback:
                out[k] = fallback.get(k)
        return out, reason
    except Exception:
        return None, None


class Config:
    """Configuration constants for the script."""
    # Script/code base directory (this checkout)
    # Check testing environment first, fall back to server path.
    # When run from Apache, __file__ may resolve incorrectly via NFS.
    _TEST_CODE_BASE = Path('/home/steinar/norskmeteornettverk.no/nmn')
    _SERVER_CODE_BASE = Path('/home/httpd/norskmeteornettverk.no/nmn')
    _RESOLVED_CODE_BASE = Path(__file__).resolve().parents[1]

    # Determine which path to use
    # Use try-except for exists() checks because www-data may not have
    # permission to access /home/steinar/, causing PermissionError
    try:
        _test_exists = _TEST_CODE_BASE.exists()
    except (PermissionError, OSError):
        _test_exists = False

    try:
        _server_exists = _SERVER_CODE_BASE.exists()
    except (PermissionError, OSError):
        _server_exists = False

    if _test_exists:
        CODE_BASE_DIR = _TEST_CODE_BASE
        _CODE_BASE_SOURCE = 'TEST'
    elif _server_exists:
        CODE_BASE_DIR = _SERVER_CODE_BASE
        _CODE_BASE_SOURCE = 'SERVER'
    else:
        CODE_BASE_DIR = _RESOLVED_CODE_BASE
        _CODE_BASE_SOURCE = 'RESOLVED'

    @classmethod
    def log_paths(cls):
        """Log the path configuration for debugging."""
        logging.info(f"Config: CODE_BASE_DIR source = {cls._CODE_BASE_SOURCE}")
        logging.info(f"Config: CODE_BASE_DIR = {cls.CODE_BASE_DIR}")
        try:
            _exists = cls.CODE_BASE_DIR.exists()
        except (PermissionError, OSError):
            _exists = False
        logging.info(f"Config: CODE_BASE_DIR exists = {_exists}")
        logging.info(f"Config: BIN_DIR = {cls.BIN_DIR}")
        try:
            _bin_exists = cls.BIN_DIR.exists()
        except (PermissionError, OSError):
            _bin_exists = False
        logging.info(f"Config: BIN_DIR exists = {_bin_exists}")
        logging.info(f"Config: BASE_HTTP_DIR = {cls.BASE_HTTP_DIR}")
        logging.info(f"Config: METEOR_DATA_DIR = {cls.METEOR_DATA_DIR}")

    # Base directory for all meteor data on the local server.
    # Prefer the canonical server path if it exists to avoid writing into a
    # different tree during fetch mode.
    _CANONICAL_HTTP_DIR = Path('/home/httpd/norskmeteornettverk.no')
    try:
        _canonical_exists = _CANONICAL_HTTP_DIR.exists()
    except (PermissionError, OSError):
        _canonical_exists = False
    BASE_HTTP_DIR = _CANONICAL_HTTP_DIR if _canonical_exists else CODE_BASE_DIR

    METEOR_DATA_DIR = BASE_HTTP_DIR / 'meteor'
    # Always use scripts from this checkout to avoid running stale code.
    BIN_DIR = CODE_BASE_DIR / 'bin'
    STATIONS_FILE = BASE_HTTP_DIR / 'data' / 'stations.json'

    # Bandwidth limit for rsync in KB/s
    BW_LIMIT_DEFAULT = '1000'
    BW_LIMIT_SLOW = '150'

    # Number of times to retry rsync on failure
    RSYNC_RETRIES = 5
    RETRY_DELAY_SECONDS = 60

    # Directory search window for merging events (in seconds)
    EVENT_MERGE_WINDOW = 8

    # Image processing settings
    SVG_DEFAULT_DPI = 300
    SVG_MAP_DPI = 80
    SVG_DARKFLIGHT_DPI = 450
    SVG_BRIGHT_DPI = 240
    SVG_ORBIT_DPI = 100
    
    # Tweet settings
    MAX_EVENT_AGE_FOR_TWEET_HOURS = 4.0


# --- Internationalization (i18n) Setup ---
SUPPORTED_LANGS = ['nb', 'en', 'de', 'cs', 'fi', 'lv']
DEFAULT_LANG = 'nb'
_LOC_DIR_CANDIDATES = [
    Config.BIN_DIR / 'loc',
    Config.CODE_BASE_DIR / 'server' / 'loc',
    Config.CODE_BASE_DIR.parent / 'bin' / 'loc',
]
LOC_DIR = next((p for p in _LOC_DIR_CANDIDATES if p.is_dir()), _LOC_DIR_CANDIDATES[0])

# Cache loaded translations so repeated calls in the same process do not re-read JSON.
_TRANSLATION_CACHE: dict[str, dict] = {}

def load_translations(lang_code: str) -> dict:
    """Loads the translation dictionary for a given language, with fallback to default."""
    cached = _TRANSLATION_CACHE.get(lang_code)
    if cached is not None:
        return cached

    default_path = LOC_DIR / f"{DEFAULT_LANG}.json"
    lang_path = LOC_DIR / f"{lang_code}.json"

    translations = {}
    if default_path.exists():
        with default_path.open('r', encoding='utf-8') as f:
            try:
                translations = json.load(f)
            except json.JSONDecodeError as e:
                logging.error(f"Error parsing default translations {default_path}: {e}")
                
    if lang_code != DEFAULT_LANG and lang_path.exists():
        with lang_path.open('r', encoding='utf-8') as f:
            try:
                translations.update(json.load(f))
            except json.JSONDecodeError as e:
                logging.error(f"Error parsing language file {lang_path}: {e}")

    _TRANSLATION_CACHE[lang_code] = translations
    return translations


def _make_template_translations(translations: dict, prefix: str = '') -> dict:
    """Return a translations dict where every leaf string is a placeholder token.

    Plot geometry is language-independent; only text changes. Rendering a plot
    once with placeholder tokens lets us create language-specific outputs later
    by string substitution instead of re-executing matplotlib/cartopy/SPICE.
    """
    template = {}
    for key, value in translations.items():
        path = f"{prefix}_{key}" if prefix else key
        if isinstance(value, dict):
            template[key] = _make_template_translations(value, path)
        elif isinstance(value, str):
            template[key] = f"NMN_I18N_{path.upper()}__"
        else:
            template[key] = value
    return template


def _collect_leaf_translations(translations: dict, prefix: str = '', out: dict = None) -> dict:
    """Flatten a nested translations dict into {placeholder_token: real_string}."""
    if out is None:
        out = {}
    for key, value in translations.items():
        path = f"{prefix}_{key}" if prefix else key
        if isinstance(value, dict):
            _collect_leaf_translations(value, path, out)
        elif isinstance(value, str):
            out[f"NMN_I18N_{path.upper()}__"] = value
    return out


def _apply_translations_to_text(text: str, translation_map: dict, is_html: bool = False) -> str:
    """Replace placeholder tokens in text with translated strings.

    For HTML/JSON files the quoted-token form is replaced first with a
    json.dumps() representation so embedded quotes remain valid. The raw token
    form is then replaced for SVG text elements or plain text.
    """
    for token, value in translation_map.items():
        if is_html:
            text = text.replace(f'"{token}"', json.dumps(value))
        text = text.replace(token, value)
    return text


def load_station_display_names() -> dict:
    """Returns a dict mapping ASCII station name -> display name (with proper Unicode).
    
    Falls back to title-cased ASCII name if no display_name is set.
    """
    display_names = {}
    try:
        with Config.STATIONS_FILE.open('r', encoding='utf-8') as f:
            stations_data = json.load(f)
        for entry in stations_data.values():
            station = entry.get('station', {})
            name = station.get('name', '')
            if name:
                display_names[name] = station.get('display_name', name.title())
    except Exception as e:
        logging.warning(f"Could not load station display names: {e}")
    return display_names


_STATION_DISPLAY_NAMES = load_station_display_names()


def setup_logging(log_file_path: Path):
    """Configures logging to file and console."""
    log_file_path.parent.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    # Remove any existing handlers to avoid duplicates when called multiple times.
    for h in list(root_logger.handlers):
        try:
            h.close()
        except Exception:
            pass
        root_logger.removeHandler(h)
    root_logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(log_file_path, mode='a')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s:%(levelname)s:%(name)s:%(message)s'))
    root_logger.addHandler(file_handler)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
    root_logger.addHandler(console_handler)


def restore_terminal_state():
    """
    Restores the terminal settings to a sane state on exit.
    This fixes issues where subprocesses (like oysttyer or ssh) disable
    terminal echo and fail to restore it.
    """
    try:
        # 'stty sane' restores terminal settings (including echo)
        subprocess.run(['stty', 'sane'], check=False)
    except Exception:
        # If stty isn't available or fails (e.g. cron job), ignore it.
        pass


def run_command(command, cwd=None, check=False, shell=False, stream_output=False):
    """Runs an external command using subprocess.run."""
    logging.info(f"Running command: {' '.join(command) if isinstance(command, list) else command}")
    
    capture_props = {} if stream_output else {'capture_output': True, 'text': True}

    try:
        process = subprocess.run(
            command,
            cwd=cwd,
            check=check,
            shell=shell,
            **capture_props
        )
        if not stream_output:
            if process.stdout:
                logging.info(process.stdout)
            if process.stderr:
                logging.warning(process.stderr)
        return process
    except subprocess.CalledProcessError as e:
        logging.error(f"Command failed with exit code {e.returncode}: {e.cmd}")
        if not stream_output:
            logging.error(f"STDOUT: {e.stdout}")
            logging.error(f"STDERR: {e.stderr}")
        raise
    except Exception as e:
        logging.error(f"An unexpected error occurred while running command: {command}. Error: {e}")
        raise


def fetch_data(station: str, port: str, remote_dir: str, local_dir: Path) -> bool:
    """Fetches data from a remote station using rsync with retries."""
    local_dir.mkdir(parents=True, exist_ok=True)
    speed = Config.BW_LIMIT_SLOW if station == 'kristiansand' else Config.BW_LIMIT_DEFAULT
    host = station if port == '0' else '192.168.2.10'
    ssh_port = '22' if port == '0' else port

    # Hardening notes:
    # - --safe-links keeps in-tree symlinks but drops links that point
    #   outside the transferred tree, so a station cannot make Apache or a
    #   later chmod/copy follow a link to e.g. /etc/passwd.
    # - The extra excludes keep station-planted executable/config files
    #   (.php, .htaccess) and deserialization caches (.pkl) out of the
    #   publicly served tree.
    rsync_cmd = [
        'rsync', '-av', '--safe-links',
        '--exclude', 'frame-*',
        '--exclude', '*.pkl', '--exclude', '*.php', '--exclude', '*.pht*',
        '--exclude', '*.phar', '--exclude', '*.cgi', '--exclude', '*.pl',
        '--exclude', '*.shtml', '--exclude', '*.py', '--exclude', '*.pyc',
        '--exclude', '*.pyo', '--exclude', '*.sh',
        '--exclude', '.htaccess', '--exclude', '.htpasswd',
        f'--bwlimit={speed}',
        # accept-new pins the host key on first contact instead of accepting
        # a changed/spoofed key on every connect (StrictHostKeyChecking=no).
        # --timeout aborts on a stalled transfer so a hung station cannot
        # keep the fetch worker alive forever.  The CONNECT timeout must
        # go through ssh's -o ConnectTimeout: rsync's --contimeout only
        # applies to rsync-daemon (rsync://) connections and is a fatal
        # usage error over -e ssh.
        '--timeout=600',
        '--progress', '-e', f'ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -p {ssh_port}',
        f'meteor@{host}:{shlex.quote(remote_dir)}/', str(local_dir)
    ]

    for attempt in range(Config.RSYNC_RETRIES):
        logging.info(f"Rsync attempt {attempt + 1}/{Config.RSYNC_RETRIES}...")
        result = run_command(rsync_cmd, stream_output=True)
        if result.returncode == 0:
            logging.info("Rsync completed successfully.")
            ssh_cmd = ['ssh', '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=5',
                       '-p', ssh_port, f'meteor@{host}', 'touch', shlex.quote(f'{remote_dir}/uploaded')]
            try:
                subprocess.run(ssh_cmd, check=False, capture_output=True, timeout=30)
            except subprocess.TimeoutExpired:
                logging.warning("SSH touch command timed out, but data was fetched successfully.")
            except Exception as e:
                logging.warning(f"SSH touch command failed: {e}")
            return True
        logging.warning(f"Rsync failed. Retrying in {Config.RETRY_DELAY_SECONDS} seconds...")
        time.sleep(Config.RETRY_DELAY_SECONDS)

    logging.error("Rsync failed after multiple retries. Network error.")
    return False


def set_permissions(directory: Path):
    """Recursively sets directory and file permissions.

    Symlinks are skipped: chmod(2) follows links, so a station-planted link
    could otherwise get the fetch user's chmod applied to an arbitrary
    target (rsync --safe-links already limits this, but stay defensive).
    """
    for root, dirs, files in os.walk(directory):
        for d in dirs:
            p = Path(root, d)
            if p.is_symlink():
                continue
            try:
                p.chmod(0o775)
            except OSError as e:
                logging.debug(f"Could not set permissions on dir {root}/{d}: {e}")
        for f in files:
            p = Path(root, f)
            if p.is_symlink():
                continue
            try:
                p.chmod(0o664)
            except OSError as e:
                logging.debug(f"Could not set permissions on file {root}/{f}: {e}")


def to_cartesian(az: float, alt: float) -> list:
    """Converts Azimuth/Altitude to Cartesian coordinates."""
    az_rad = np.radians(az)
    alt_rad = np.radians(alt)
    return [
        np.cos(alt_rad) * np.cos(az_rad),
        np.cos(alt_rad) * np.sin(az_rad),
        np.sin(alt_rad)
    ]


def from_cartesian(p: list) -> tuple:
    """Converts Cartesian coordinates to Azimuth/Altitude."""
    az = np.degrees(np.arctan2(p[1], p[0]))
    alt = np.degrees(np.arcsin(p[2]))
    return (np.fmod(az + 360, 360), alt)


def create_centroid_file(local_dir: Path):
    """Reads event data, recalculates coordinates, and writes centroid2.txt."""
    event_file = local_dir / 'event.txt'
    centroid_file = local_dir / 'centroid2.txt'
    
    if not event_file.is_file():
        # This is expected for some directories, silent return or debug log only
        return

    obs = configparser.ConfigParser()
    try:
        obs.read(event_file)

        coordinates = obs.get('trail', 'coordinates').split()
        timestamps = obs.get('trail', 'timestamps').split()
        az1_str, alt1_str = obs.get('summary', 'startpos').split()
        az2_str, alt2_str = obs.get('summary', 'endpos').split()
    except Exception as e:
        logging.error(f"Failed to parse event.txt file {event_file}: {e}")
        return

    p1 = to_cartesian(float(az1_str), float(alt1_str))
    p2 = to_cartesian(float(az2_str), float(alt2_str))

    coordinates2 = []
    for c in coordinates:
        try:
            if ',' not in c:
                raise ValueError("missing comma")
            az3_str, alt3_str = c.split(',', 1)
            p3 = to_cartesian(float(az3_str), float(alt3_str))
            t = np.cross(np.cross(p1, p2), np.cross(p3, np.cross(p1, p2)))
            norm_t = np.linalg.norm(t)
            if norm_t > 0:
                coordinates2.append(from_cartesian(t / norm_t))
            else:
                coordinates2.append((0, 0))
        except Exception as e:
            logging.warning(f"Skipping malformed coordinate token '{c}' in {event_file}: {e}")
            coordinates2.append((0, 0))

    try:
        # Attempt to find the observation file to get the station code
        code = obs.get('station', 'code', fallback='').strip()
        if not code:
            obs_file = next(local_dir.glob('*[0-9][0-9].txt'))
            code = obs_file.read_text().split()[12]
    except (StopIteration, IndexError, configparser.NoOptionError, configparser.NoSectionError):
        # Fallback: try to guess code from directory name if file parse fails
        code = local_dir.parent.name.upper()
        if len(code) > 3: code = code[:3]

    try:
        with centroid_file.open('w', encoding='utf-8') as f:
            for i, (t_str, (az, alt)) in enumerate(zip(timestamps, coordinates2)):
                t_float = float(t_str)
                dt = t_float - float(timestamps[0])
                gm_time = time.gmtime(t_float)
                
                main_timestamp = time.strftime('%Y-%m-%d %H:%M:%S', gm_time)
                fractional_second = f"{t_float % 1:.2f}".split('.')[1]
                
                output_line = (
                    f"{i} {dt:.2f} {alt:.2f} {az:.2f} 1.0 {code} "
                    f"{main_timestamp}.{fractional_second} UTC"
                )
                f.write(output_line + '\n')
        logging.info(f"Generated centroid2.txt for {local_dir}")
    except Exception as e:
        logging.error(f"Failed to write centroid2.txt in {local_dir}: {e}")


def find_and_merge_event_directory(base_date: datetime.datetime, station: str, current_local_dir: Path):
    """Searches for an existing event directory and merges the current data into it."""
    date_str = base_date.strftime('%Y%m%d')
    time_str = base_date.strftime('%H%M%S')
    
    for i in range(-Config.EVENT_MERGE_WINDOW, Config.EVENT_MERGE_WINDOW + 1):
        if i == 0:
            continue
            
        target_date = base_date + datetime.timedelta(seconds=i)
        target_dir = Config.METEOR_DATA_DIR / target_date.strftime('%Y%m%d/%H%M%S')

        if target_dir.is_dir():
            logging.info(f"Merging event into existing directory: {target_dir}")
            
            station_dest_dir = target_dir / station / current_local_dir.name
            station_dest_dir.mkdir(parents=True, exist_ok=True)
            
            for f in current_local_dir.glob('*'):
                destination_file = station_dest_dir / f.name
                try:
                    os.replace(f, destination_file)
                except OSError as e:
                    logging.error(f"Could not move {f} to {destination_file}: {e}")
            
            try:
                shutil.rmtree(current_local_dir.parent.parent)
            except OSError as e:
                logging.error(f"Could not remove original event dir {current_local_dir.parent.parent}: {e}")

            return target_dir

    return Config.METEOR_DATA_DIR / date_str / time_str


def svg_to_jpg(svg_path: Path, jpg_path: Path, dpi: int):
    """Converts an SVG file to JPG using CairoSVG and Pillow."""
    if not LIBS_AVAILABLE:
        logging.warning("CairoSVG or Pillow not installed. Skipping SVG to JPG conversion.")
        return
    if not svg_path.exists():
        logging.warning(f"SVG file not found, cannot convert: {svg_path}")
        return

    try:
        png_data = cairosvg.svg2png(url=str(svg_path), dpi=dpi)
        png_image = Image.open(io.BytesIO(png_data))

        bbox = png_image.getbbox()
        trimmed_image = png_image.crop(bbox) if bbox else png_image
        bordered_image = ImageOps.expand(trimmed_image, border=10, fill='white')

        final_image = Image.new("RGB", bordered_image.size, "white")
        if bordered_image.mode == 'RGBA':
            final_image.paste(bordered_image, (0, 0), bordered_image.split()[3])
        else:
            final_image.paste(bordered_image, (0, 0))
        
        final_image.save(jpg_path, 'JPEG', quality=95)
        logging.info(f"Successfully converted {svg_path.name} to {jpg_path.name}")

    except Exception as e:
        logging.error(f"Error during SVG to JPG conversion for {svg_path.name}: {e}")


def get_location_from_coords(lat, lon) -> str:
    """Reverse geocodes coordinates to a municipality name using the reverse-geocode module."""
    municipality = ''
    try:
        coordinates = [(lat, lon)]
        results = reverse_geocode.search(coordinates)

        if results:
            municipality = results[0].get('city', '')
        else:
            logging.warning(f"Reverse geocode returned no results for {coordinates[0]}.")

    except Exception as e:
        logging.error(f"An error occurred while using the reverse_geocode module: {e}")

    return municipality.strip()


def _fmt_mass(m_kg, t=None):
    if m_kg is None or not np.isfinite(m_kg):
        return (t or {}).get('df_unreliable', 'unreliable')
    if m_kg <= 0:
        return '0 g'
    for div, unit in ((1000., 't'), (1., 'kg'), (1e-3, 'g')):
        if m_kg >= div:
            return f"{m_kg/div:.3g} {unit}"
    return f"{m_kg*1e6:.3g} mg"


def _append_darkflight_table(event_dir: Path, results: dict, langs, default_lang):
    """Write a darkflight summary HTML fragment per language."""
    for lang in langs:
        try:
            t = load_translations(lang)
            file_prefix = '' if lang == default_lang else f'{lang}_'
            end = results['end_state']
            rows = [
                f'<tr><td>{t.get("df_end_position", "End position")}:</td>'
                f'<td>{end["lat"]:.4f}N {end["lon"]:.4f}E, {end["h_m"]/1000:.1f} km</td></tr>',
                f'<tr><td>{t.get("df_end_speed", "End speed")}:</td>'
                f'<td>{end["v_end_ms"]/1000:.1f} km/s</td></tr>',
            ]
            # 'assumed' = magnitude-anchored scenarios; only a fully
            # unconstrained run has no scenario mass at all.  Older
            # results without mass_status fall back to the reliability
            # check as before.
            mass_status = results.get('mass_status')
            unconstrained = (mass_status == 'unconstrained' or
                             (mass_status is None
                              and results.get('reliability') != 'ok'))
            magnitude = results.get('magnitude_input') or results.get('mag_anchor')
            anchor = results.get('mag_anchor') or {}
            anchored = bool(anchor.get('m_fade_est_kg'))
            panchor = results.get('phot_anchor') or {}
            panchored = bool(panchor.get('m_fade_est_kg'))
            if magnitude is not None:
                rows.append(
                    f'<tr><td>{t.get("df_peak_mag", "Supplied peak magnitude (100 km)")}:</td>'
                    f'<td>{magnitude["peak_mag"]:.1f}</td></tr>')
                if not anchored:
                    rows.append(
                        f'<tr><td colspan="2" style="font-size:smaller;font-style:italic">'
                        f'{t.get("df_peak_mag_note", "Peak brightness alone does not determine total or surviving mass; a measured light curve and fragmentation constraints are needed.")}'
                        f'</td></tr>')
            # a constrained dynamical estimate supersedes the coarser
            # magnitude/photometric anchors — show only one mass estimate
            dynamical_ok = (not unconstrained
                            and bool(results.get('entry_estimates')))
            if (anchored or panchored) and not dynamical_ok:
                SURV_FLOOR_KG = 0.005   # surviving masses below 5 g are
                                        # effectively zero; a photometric
                                        # lower boundary in the combined
                                        # estimate is clamped to this floor
                anchors = [a for a in (anchor, panchor) if a.get('m_fade_est_kg')]
                entry_vals = [a['m_entry_est_kg'] for a in anchors]
                # when combining bounds the lower boundary is clamped to the
                # floor so a saturated-clipped ~0 cannot collapse the mean
                floor = SURV_FLOOR_KG if len(entry_vals) > 1 else 0.0
                m_entry_est = float(np.exp(np.mean(
                    np.log([max(v, floor) for v in entry_vals]))))
                # surviving mass must stay below the entry mass: apply the
                # geometric-mean survival fraction to the combined entry mass
                f_mids = []
                for a in anchors:
                    fl, fh = (a.get('survival_frac')
                              or (a['m_surv_lo_kg'] / a['m_entry_est_kg'],
                                  a['m_surv_hi_kg'] / a['m_entry_est_kg']))
                    f_mids.append(float(np.sqrt(fl * fh)))
                m_surv_est = m_entry_est * float(np.exp(np.mean(np.log(f_mids))))
                if m_surv_est < SURV_FLOOR_KG:
                    m_surv_est = 0.0
                est = t.get('df_estimated', 'estimated')
                rows.append(
                    f'<tr><td>{t.get("df_entry_mass", "Estimated entry mass")}:</td>'
                    f'<td>~{_fmt_mass(m_entry_est, t)} ({est})</td></tr>')
                rows.append(
                    f'<tr><td>{t.get("df_surviving_mass", "Estimated surviving mass")}:</td>'
                    f'<td>~{_fmt_mass(m_surv_est, t)} ({est})</td></tr>')
            if unconstrained and not (anchored or panchored):
                rows.append(
                    f'<tr><td>{t.get("df_surviving_mass", "Estimated surviving mass")}:</td>'
                    f'<td>{t.get("df_mass_unknown", "Not constrained")}</td></tr>')
            elif not unconstrained and results.get('entry_estimates'):
                est = next((e for e in results['entry_estimates']
                            if e['rho'] == results.get('density_ref_kg_m3', 3500)),
                           results['entry_estimates'][0])
                lo, hi = est.get('m_fade_lo', 0), est.get('m_fade_hi')
                rng_txt = (f'{_fmt_mass(lo, t)}–{_fmt_mass(hi, t)}'
                           if hi and np.isfinite(hi) and hi / max(lo, 1e-12) <= 20
                           else t.get('df_poorly_constrained', 'poorly constrained'))
                rows.append(
                    f'<tr><td>{t.get("df_entry_mass", "Estimated entry mass")}:</td>'
                    f'<td>~{_fmt_mass(est["m_entry_kg"], t)}'
                    f' ({t.get("df_estimated", "estimated")})</td></tr>')
                rows.append(
                    f'<tr><td>{t.get("df_surviving_mass", "Estimated surviving mass")}:</td>'
                    f'<td>~{_fmt_mass(est["m_fade_kg"], t)} ({rng_txt})</td></tr>')
            ph = (results.get('photometric') or {}).get('m_phot_kg')
            if ph and not (anchored or panchored):
                rows.append(
                    f'<tr><td>{t.get("df_mass_kind_phot", "Luminous mass-loss proxy (not surviving mass)")}:</td>'
                    f'<td>~{_fmt_mass(ph, t)}'
                    f' ({t.get("df_estimated", "estimated")})</td></tr>')
            if unconstrained and not (anchored or panchored):
                rows.append(
                    f'<tr><td colspan="2" style="font-size:smaller;font-style:italic">'
                    f'{t.get("df_mass_unknown_note", "Surviving mass is not constrained. Tracks show hypothetical 5 g–5 kg release masses, not evidence of meteorite survival.")}'
                    f'</td></tr>')
            s0 = next((s for s in results['scenarios'] if s['name'] == 'S0_intact'), None)
            if not unconstrained and s0 and s0['impacts'] and s0['impacts'][0].get('landed', True):
                imp = s0['impacts'][0]
                rows.append(
                    f'<tr><td>{t.get("df_impact", "Predicted impact")}:</td>'
                    f'<td>{imp["lat"]:.4f}N {imp["lon"]:.4f}E'
                    f' ({_fmt_mass(imp["m"])}, v={imp["v"]:.0f} m/s)</td></tr>')
            mc = results.get('mc') or {}
            mc_impacts = mc.get('impacts') or []
            # older darkflight.json files lack 'anchor': treat an
            # unconstrained result without it as hypothetical
            mc_hypothetical = (bool(mc.get('hypothetical'))
                               or (unconstrained and not mc.get('anchor')))
            mc_mag_anchored = mc.get('anchor') == 'magnitude'
            if mc_impacts:
                lats = [i['lat'] for i in mc_impacts]
                lons = [i['lon'] for i in mc_impacts]
                if mc_mag_anchored:
                    area_label = t.get('df_fall_area_mag',
                                       'Fall area (MC, magnitude-anchored)')
                elif mc_hypothetical:
                    area_label = t.get('df_fall_area_assumed',
                                       'Modelled fall area (MC)')
                else:
                    area_label = t.get('df_fall_area', 'Fall area (MC)')
                rows.append(
                    f'<tr><td>{area_label}:</td>'
                    f'<td>{min(lats):.3f}-{max(lats):.3f}N, '
                    f'{min(lons):.3f}-{max(lons):.3f}E</td></tr>')
                if mc_hypothetical:
                    rows.append(
                        f'<tr><td colspan="2" style="font-size:smaller;font-style:italic">'
                        f'{t.get("df_mc_assumed_note", "Monte Carlo samples fragment masses evenly across the 5 g–5 kg range (logarithmic scale) at the end of luminous flight.")}'
                        f'</td></tr>')
            elif mc_hypothetical and mc.get('attempted'):
                rows.append(
                    f'<tr><td colspan="2" style="font-size:smaller;font-style:italic">'
                    f'{t.get("df_mc_no_impacts", "No sampled fragments reached the ground, so no MC area is drawn. This does not establish zero surviving mass.")}'
                    f'</td></tr>')
            frag = (f'<div class="text-section">'
                    f'{t.get("dark_flight", "Dark flight")}</div>'
                    f'<table class="dftable">' + ''.join(rows) + '</table>'
                    f'<a href="darkflight.kml">KML</a> | '
                    f'<a href="darkflight.geojson">GeoJSON</a> | '
                    f'<a href="darkflight.json">JSON</a>')
            if lang != 'en':
                frag = re.sub(r'(?<=\d)\.(?=\d)', ',', frag)
            (event_dir / f"{file_prefix}darkflight_table.html").write_text(
                frag, encoding='utf-8')
        except Exception as e:
            logging.warning(f"darkflight table for {lang} failed: {e}")


def generate_triangulation_html_report(output_path: Path, resdat, orbit_data, placename, translations: dict, lang: str):
    """Generates the language-specific HTML tables that depend on triangulation results."""
    
    with output_path.open('w', encoding='utf-8') as f:
        table1 = f"""
<b>{translations.get("atmospheric_trajectory", "Meteor's Atmospheric Trajectory")}</b>:<br>
<table border=1>
    <tr><td>{translations.get("start_height", "Start height")}:</td><td> {resdat.height[0]:.1f} km</td></tr>
    <tr><td>{translations.get("end_height", "End height")}:</td><td> {resdat.height[1]:.1f} km</td></tr>
    <tr><td>{translations.get("start_position", "Start position")}:</td><td> {resdat.lat1[0]:.3f}N {resdat.long1[0]:.3f}E</td></tr>
    <tr><td>{translations.get("end_position", "End position")}:</td><td> {resdat.lat1[1]:.3f}N {resdat.long1[1]:.3f}E</td></tr>
    <tr><td>{translations.get("direction", "Direction")}:</td><td> {np.fmod(orbit_data['az'] + 360, 360):.1f}°</td></tr>
    <tr><td>{translations.get("inclination_angle", "Inclination angle")}:</td><td> {orbit_data['alt']:.1f}°</td></tr>
"""
        if orbit_data.get('entry_speed') is not None and orbit_data['entry_speed'] > 0:
            table1 += f"    <tr><td>{translations.get('entry_speed', 'Entry speed')}:</td><td> {orbit_data['entry_speed']:.1f} km/s</td></tr>\n"

        if orbit_data['valid']:
            ramin = int(orbit_data['ra'] * 24 * 60 / 360)
            # The showername passed in orbit_data should now be correctly translated
            shower_name = translations.get("sporadic", "sporadic") if not orbit_data.get('showername') else orbit_data['showername']
            table1 += f"""
    <tr><td>{translations.get("radiant_ra", "Radiant R.A.")}:</td><td> {ramin // 60:02d}:{ramin % 60:02d} ({orbit_data['ra']:.1f}°)</td></tr>
    <tr><td>{translations.get("radiant_dec", "Radiant Dec.")}:</td><td> {orbit_data['dec']:.1f}°</td></tr>
    <tr><td>{translations.get("meteor_shower", "Meteor Shower")}:</td><td align=center> {html.escape(str(shower_name))}</td></tr>
"""
        table1 += "</table>"
        
        # Use comma as decimal separator for languages other than English
        # Only replace '.' between digits to avoid clobbering label text (e.g. R.A., Dekl.)
        if lang != 'en':
            table1 = re.sub(r'(?<=\d)\.(?=\d)', ',', table1)
        
        f.write('<table><tr><td valign=top>\n')
        f.write(table1)
        f.write('\n</td><td valign=top>\n')

        if orbit_data['valid']:
            table2 = f"""
<b>{translations.get("orbital_elements", "Meteoroid's Orbital Elements")}</b>:<br>
<table border=1>
    <tr><td>{translations.get("perihelion_dist", "Perihelion distance")}:</td><td> {orbit_data['rp']:.3f} AU</td></tr>
    <tr><td>{translations.get("eccentricity", "Eccentricity")}:</td><td> {orbit_data['ecc']:.3f}</td></tr>
    <tr><td>{translations.get("inclination", "Inclination")}:</td><td> {orbit_data['inc']:.1f}°</td></tr>
    <tr><td>{translations.get("longitude_node", "Long. of Asc. Node")}:</td><td> {orbit_data['lnode']:.1f}°</td></tr>
    <tr><td>{translations.get("arg_periapsis", "Argument of Perihelion")}:</td><td> {orbit_data['argp']:.1f}°</td></tr>
    <tr><td>{translations.get("mean_anomaly", "Mean Anomaly")}:</td><td> {orbit_data['m0']:.1f}°</td></tr>
    <tr><td>{translations.get("epoch", "Epoch")}:</td><td> {html.escape(str(orbit_data['t0']))}</td></tr>
</table>
"""
            if lang != 'en':
                table2 = re.sub(r'(?<=\d)\.(?=\d)', ',', table2)
            f.write(table2)
    
        f.write('</td></tr></table>')


def generate_station_html_report(output_path: Path, event_dir: Path, translations: dict,
                                 file_prefix: str = ''):
    """Generates the language-specific station HTML file with full details.

    The output is pure HTML: all existence checks are performed here at
    generation time so the file can be served with readfile() — the previous
    version embedded <?php blocks which would execute when include()d.
    """
    with output_path.open('w', encoding='utf-8') as f:
        station_files = sorted(event_dir.glob('*/*/event.txt'))
        for event_file in station_files:
            station = event_file.parent.parent.name
            cam = event_file.parent.name
            # These names are interpolated into generated HTML — restrict to a
            # strict charset and skip malformed directory names.
            if not (re.fullmatch(r'[A-Za-z0-9_-]+', station)
                    and re.fullmatch(r'[A-Za-z0-9_-]+', cam)):
                logging.warning(f"Skipping event file with unsafe dir names: {event_file}")
                continue
            location = _STATION_DISPLAY_NAMES.get(station, station.title())

            cfg = configparser.ConfigParser()
            try:
                cfg.read(event_file)
                ts_float = float(cfg.get('trail', 'timestamps').split()[0])
            except Exception as e:
                logging.warning(f"Could not parse event file {event_file}: {e}")
                continue

            ts_utc = datetime.datetime.fromtimestamp(ts_float, tz=pytz.utc)
            ts_str = ts_utc.strftime('%Y%m%d%H%M%S')

            code = ''
            try:
                code = cfg.get('station', 'code', fallback='').strip()
            except Exception:
                code = ''

            if not code:
                obs_txt_file = event_file.parent / f"{station}-{ts_str}.txt"
                if obs_txt_file.exists():
                    try:
                        code = obs_txt_file.read_text().split()[12]
                    except IndexError:
                        pass

            url_base_path = f'/meteor/{event_dir.parent.name}/{event_dir.name}/{station}'
            ts = f"{station}-{ts_str}"
            cam_dir = event_dir / station / cam

            def _esc(v):
                return html.escape(str(v), quote=True)

            def _exists(name):
                return (cam_dir / name).is_file()

            def _url(name):
                return _esc(f'{url_base_path}/{cam}/{name}')

            def _link(name, label):
                return f'• <a href="{_url(name)}">{_esc(label)}</a><br> '

            # Preview image cascade (mirrors the old PHP template).
            preview_img = preview_href = None
            if _exists(f'{ts}-gnomonic-grid.jpg'):
                preview_img = f'{ts}-gnomonic-grid.jpg'
                preview_href = f'{ts}-gnomonic.mp4' if _exists(f'{ts}-gnomonic.mp4') else preview_img
            elif _exists(f'{ts}-grid.jpg'):
                preview_img = f'{ts}-grid.jpg'
                preview_href = f'{ts}-grid.mp4' if _exists(f'{ts}-grid.mp4') else preview_img
            elif _exists(f'{ts}.jpg'):
                preview_img = f'{ts}.jpg'
                if _exists(f'{ts}-orig.mp4'):
                    preview_href = f'{ts}-orig.mp4'
                elif _exists(f'{ts}.mp4'):
                    preview_href = f'{ts}.mp4'
                else:
                    preview_href = preview_img

            # Language-specific brightness plot with fallback to default.
            brightness = None
            for cand in (f'{file_prefix}brightness.jpg', 'brightness.jpg'):
                if _exists(cand):
                    brightness = cand
                    break

            tr = lambda k, d: translations.get(k, d)
            parts = [
                '<div class="container">\n  <div class="column">\n'
                f'<h1>{_esc(location)} ({_esc(code)}) {_esc(cam)}</h1>\n'
                '    <div style="text-align: center;">\n'
            ]
            if _exists('fireball_neg.webm'):
                parts.append(
                    f'        <a href="{_url("fireball_orig.webm")}"><video autoplay loop muted'
                    f' playsinline style="max-width: 800px; width: 100%; height: auto;'
                    f' border: 1px solid black;"><source src="{_url("fireball_neg.webm")}"'
                    ' type="video/webm"></video></a><br>\n')
            elif _exists('fireball.jpg'):
                parts.append(
                    f'        <a href="{_url("fireball.jpg")}"><img src="{_url("fireball.jpg")}"'
                    ' style="max-width: 800px; width: 100%; height: auto;" alt="fireball"><br></a>\n')
            parts.append('    </div>\n<table><tr><td valign=top>\n')
            if preview_img:
                parts.append(f'<a href="{_url(preview_href)}"><img src="{_url(preview_img)}" width=768 alt="preview"></a>\n')
            parts.append(f'</td>\n<td valign=top>\n<table border=1>\n<tr><td><b>{_esc(tr("videos", "Videos:"))}</b><br>\n')

            if _exists(f'{ts}-gnomonic.mp4'):
                parts.append(_link(f'{ts}-gnomonic.mp4', tr('gnomonic', 'Gnomonic')))
            if _exists(f'{ts}-gnomonic-grid.mp4'):
                parts.append(_link(f'{ts}-gnomonic-grid.mp4', tr('gnomonic_with_coords', 'Gnomonic with coordinates')))
            if _exists(f'{ts}-orig.mp4'):
                parts.append(_link(f'{ts}-orig.mp4', tr('original', 'Original')))
            elif _exists(f'{ts}.mp4'):
                parts.append(_link(f'{ts}.mp4', tr('original', 'Original')))
            if _exists(f'{ts}-grid.mp4'):
                parts.append(_link(f'{ts}-grid.mp4', tr('original_with_coords', 'Original with coordinates')))

            parts.append(f'</td></tr>\n<tr><td><b>{_esc(tr("images", "Images:"))}</b><br>\n')
            for name, key, default in [
                (f'{ts}-gnomonic.jpg', 'gnomonic', 'Gnomonic'),
                (f'{ts}-gnomonic-grid.jpg', 'gnomonic_with_coords', 'Gnomonic with coordinates'),
                (f'{ts}-gnomonic-grid-uncorr.jpg', 'gnomonic_uncorrected_with_coords', 'Uncorrected gnomonic with coordinates'),
                (f'{ts}-gnomonic-labels.jpg', 'gnomonic_with_labels', 'Gnomonic with labels'),
                (f'{ts}-gnomonic-labels-uncorr.jpg', 'gnomonic_uncorrected_with_labels', 'Uncorrected gnomonic with labels'),
                (f'{ts}.jpg', 'original', 'Original'),
                (f'{ts}-grid.jpg', 'original_with_coords', 'Original with coordinates'),
                (f'{ts}-mask.jpg', 'original_with_mask', 'Original with mask'),
            ]:
                if _exists(name):
                    parts.append(_link(name, tr(key, default)))

            parts.append(f'</td></tr>\n<tr><td><b>{_esc(tr("text_files", "Text Files:"))}</b><br>\n')
            for name, key, default in [
                ('event.txt', 'detection', 'Detection'),
                (f'{ts}.txt', 'observation', 'Observation'),
                ('centroid2.txt', 'coordinates', 'Coordinates'),
                ('stderr.txt', 'error_messages', 'Error Messages'),
                ('report.log', 'log_file', 'Log'),
            ]:
                if _exists(name):
                    parts.append(_link(name, tr(key, default)))

            parts.append('</td></tr></table>\n')
            if brightness:
                parts.append(
                    f'<a href="{_url(brightness)}"><img src="{_url(brightness)}" width=400'
                    f' alt="{_esc(tr("brightness", "Brightness"))}"><br></a> ')
            parts.append('\n</td></tr></table>\n</p>\n</div></div>\n')
            f.write(''.join(parts))


def _convert_ephem_angles(obj):
    """Recursively convert ephem.Angle objects to floats for pickling."""
    # Check if it's an ephem.Angle (has __class__.__name__ but isn't a standard type)
    if hasattr(obj, '__class__') and obj.__class__.__name__ == 'Angle':
        return float(obj)
    elif isinstance(obj, dict):
        return {k: _convert_ephem_angles(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_ephem_angles(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(_convert_ephem_angles(item) for item in obj)
    elif hasattr(obj, '__dict__'):
        # For custom objects like MetrackInfo, convert their __dict__
        for attr_name in list(obj.__dict__.keys()):
            setattr(obj, attr_name, _convert_ephem_angles(getattr(obj, attr_name)))
        return obj
    return obj


class SpiceLock:
    """Cross-process lock for SPICE kernel file access using file locking."""
    def __init__(self, lock_path: Path):
        self.lock_path = lock_path
        self.lock_file = None
    
    def __enter__(self):
        # Ensure the lock file exists
        self.lock_path.touch(exist_ok=True)
        self.lock_file = open(self.lock_path, 'r')
        # Acquire exclusive lock (blocking)
        fcntl.flock(self.lock_file.fileno(), fcntl.LOCK_EX)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.lock_file:
            fcntl.flock(self.lock_file.fileno(), fcntl.LOCK_UN)
            self.lock_file.close()
        return False


def _generate_language_in_process(lang: str, event_dir_str: str, name_to_code: dict, plot_data: dict, force_plots: bool = False) -> tuple:
    """Worker function to generate outputs for one language in a separate process.

    This runs in its own process, so matplotlib and SPICE are isolated per language.
    """
    try:
        event_dir = Path(event_dir_str)
        translations = load_translations(lang)
        file_prefix = '' if lang == DEFAULT_LANG else f'{lang}_'
        
        # HTML generation
        generate_station_html_report(event_dir / f"{file_prefix}stations.html", event_dir, translations, file_prefix)
        
        current_orbit_data = {'valid': False}
        orbit_data = plot_data.get('orbit', {}) if plot_data else {}
        orbit_valid = bool(orbit_data.get('valid'))
        has_metrack = plot_data and plot_data.get('metrack_info') is not None and plot_data.get('metrack_plot_data') is not None
        has_fbspd = plot_data and plot_data.get('fbspd_plot_data') is not None

        # Fill any trajectory/orbit fields that are available, even if the orbit
        # itself was rejected (e.g. end altitude too high).  The triangulation
        # HTML report can still show atmospheric trajectory and speed.
        for key in ['entry_speed', 'az', 'alt', 'ra', 'dec', 'rp', 'ecc', 'inc',
                    'lnode', 'argp', 'm0', 't0', 'showername']:
            if key in orbit_data:
                current_orbit_data[key] = orbit_data[key]

        if orbit_valid:
            # Resolve shower name to the requested language
            raw_shower_name = orbit_data.get('showername', '')
            shower_code = None

            if raw_shower_name in translations.get('showers', {}):
                shower_code = raw_shower_name
            elif raw_shower_name and raw_shower_name.lower() in name_to_code:
                shower_code = name_to_code[raw_shower_name.lower()]

            final_shower_name = ""
            if shower_code:
                final_shower_name = translations.get('showers', {}).get(shower_code, raw_shower_name)
            else:
                if not raw_shower_name or raw_shower_name.lower() in ['sporadic', 'spo', '']:
                    final_shower_name = translations.get('sporadic', 'sporadic')
                else:
                    final_shower_name = raw_shower_name

            current_orbit_data['showername'] = final_shower_name
            current_orbit_data['showername_sg'] = final_shower_name
            current_orbit_data['valid'] = True

        # A rejected orbit does not invalidate the atmospheric trajectory.
        # Meteors ending above the orbit's altitude limits still need map,
        # height, speed, and triangulation reports.
        if has_metrack or has_fbspd:
            plot_opts = {
                'doplot': 'save',
                'interactive': True,
                'autoborders': True,
                'azonly': False,
                'mapres': 'i'
            }

            # Run metrack plots (each process has its own matplotlib)
            if has_metrack:
                generate_metrack_plots(plot_data['metrack_info'], plot_data['metrack_plot_data'],
                                       plot_opts, translations=translations, output_prefix=file_prefix)

            # Run speed plots
            if has_fbspd:
                generate_speed_plots(plot_data['fbspd_plot_data'],
                                     translations=translations, output_prefix=file_prefix)

            # Note: Orbit plots (SPICE) are done sequentially in main process to avoid lock contention

            # Convert SVG to JPG (orbit.svg is generated in main process)
            dpi_map = {'map.svg': Config.SVG_MAP_DPI}
            for svg_name in ["posvstime.svg", "spd_acc.svg", "height.svg", "map.svg"]:
                svg_path = event_dir / f"{file_prefix}{svg_name}"
                if svg_path.exists():
                    dpi = dpi_map.get(svg_name, Config.SVG_DEFAULT_DPI)
                    svg_to_jpg(svg_path, svg_path.with_suffix('.jpg'), dpi)

            # Note: Triangulation HTML report generation is done in the main process
            # after parallel plotting, since it requires resdat which isn't easily picklable

        return (lang, None, current_orbit_data)
    except Exception as e:
        return (lang, str(e), None)


def send_tweet(event_dir: Path, date: datetime.datetime, placename: str, showername_sg: str, count: int, first: bool, height_valid: bool, translations: dict):
    """Constructs and sends a tweet if conditions are met."""
    if not (count >= 2 and first and height_valid and len(sys.argv) == 4):
        logging.info("Conditions for tweeting not met (count>=2, first_run, height_valid, is_fetch_run). Skipping.")
        return
    
    meteor_registered = translations.get('tweet_meteor_registered', 'Meteor registrert')
    shower_registered_template = translations.get('tweet_shower_registered', '{shower} registrert')
    over_str = translations.get('tweet_over', 'over')
    
    tweet_base = shower_registered_template.format(shower=showername_sg.capitalize()) if showername_sg else meteor_registered
    tweet_str = f"{tweet_base} {over_str} {placename} " if placename else f"{tweet_base} "

    utc_time = date.replace(tzinfo=pytz.utc)
    local_time = utc_time.astimezone(tzlocal())
    zone_name = local_time.strftime('%Z')
    
    if zone_name == 'CET':
        zone = translations.get('timezone_cet', 'norsk normaltid')
    elif zone_name == 'CEST':
        zone = translations.get('timezone_cest', 'norsk sommertid')
    else:
        zone = zone_name
    
    tweet_str += local_time.strftime(f'%Y-%m-%d %H:%M:%S {zone}')
    link = f"https://norskmeteornettverk.no/meteor/{utc_time.strftime('%Y%m%d/%H%M%S')}/"
    
    full_tweet = f'-status="{tweet_str} {link}"'
    logging.info(f"Prepared tweet: {full_tweet}")
    
    key_solobs = '/var/www/.oysttyerkey-solobs'
    key_main = '/var/www/.oysttyerkey'
    
    for key in [key_solobs, key_main]:
        cmd = f'ulimit -t 100; /usr/bin/oysttyer -ssl -keyf={key} -silent {shlex.quote(full_tweet)}'
        try:
            subprocess.run(
                cmd,
                shell=True,
                check=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=120
            )
            logging.info(f"Successfully sent tweet using key {key}.")
        except Exception as e:
            logging.error(f"Failed to send tweet using key {key}: {e}")


def _coordinate_mapping_jump(cam_dir: Path):
    event_file = cam_dir / 'event.txt'
    try:
        cfg = configparser.ConfigParser(interpolation=None)
        cfg.read(event_file)
        def parse_pairs(raw):
            pairs = []
            for value in raw.split():
                x, y = value.split(',', 1)
                pairs.append((float(x), float(y)))
            return pairs
        positions = parse_pairs(cfg.get('trail', 'positions', fallback=''))
        coordinates = parse_pairs(cfg.get('trail', 'coordinates', fallback=''))
        if len(positions) < 2 or len(positions) != len(coordinates):
            return None
        for (x0, y0), (x1, y1), (az0, alt0), (az1, alt1) in zip(positions, positions[1:], coordinates, coordinates[1:]):
            pixel_step = math.hypot(x1 - x0, y1 - y0)
            coord_step = math.hypot(az1 - az0, alt1 - alt0)
            if coord_step >= 1.0 and (pixel_step <= 2.0 or coord_step / max(pixel_step, 1e-6) > 1.0):
                return pixel_step, coord_step
    except (OSError, ValueError, configparser.Error):
        pass
    return None


def _maybe_split_event_outliers(
    event_dir: Path,
    date: datetime.datetime,
    obs_filepath: Path,
    obs_file_paths: list,
    metrack_info,
    metrack_plot_data: dict,
    station_name_to_code: dict,
    metrack_opts: dict,
    all_stations: bool,
    use_orig_cen: bool,
    infrasound_only: bool,
    verbose: bool,
    min_speed: float = None,
    spatial_only: bool = False,
    refraction: bool = True,
):
    """
    Split the observations rejected as trajectory outliers into sibling event
    directories (<HHMMSS>_2, <HHMMSS>_3, ...) and generate a separate report
    for each. If the whole outlier group triangulates into a physically
    plausible trajectory, it becomes one multi-station split event with its
    own trajectory. Otherwise the outliers cannot belong to the same object
    and are split per station into media-only reports. The main report keeps
    only the inliers. When spatial_only is true, a rejected observation is
    moved only if its sight lines are outside the RANSAC distance threshold;
    timing/quality rejections are handled by the speed-profile split instead.
    """
    inlier_indices = metrack_plot_data.get('inlier_indices') if metrack_plot_data else None
    if not inlier_indices:
        return

    inlier_set = set(inlier_indices)
    outlier_info_list = []  # (index, cam_dir, station_dir_name, code)

    for i, obs_file in enumerate(obs_file_paths):
        if i in inlier_set:
            continue
        cam_dir = obs_file.parent
        station_dir_name = cam_dir.parent.name
        code = station_name_to_code.get(station_dir_name)
        if not code:
            try:
                code = obs_file.read_text().strip().split()[12]
            except Exception:
                code = None
        outlier_info_list.append((i, cam_dir, station_dir_name, code))

    if spatial_only:
        residuals = metrack_plot_data.get('spatial_residuals')
        if residuals is None or len(residuals) != len(obs_file_paths):
            logging.warning("No per-observation spatial residuals; skipping spatial outlier split.")
            return
        threshold = metrack_opts.get('ransac_threshold', 1.0)
        spatial_outliers = {
            i for i, _, _, _ in outlier_info_list
            if float(residuals[i]) > threshold
        }
        uncertain_outliers = {i for i, _, _, _ in outlier_info_list} - spatial_outliers
        if uncertain_outliers:
            inlier_set.update(uncertain_outliers)
            kept = [obs_file_paths[i] for i in sorted(uncertain_outliers)]
            logging.info(
                "Keeping %d rejected observation(s) in the main event because they are spatially consistent: %s",
                len(kept), ', '.join(str(p.relative_to(event_dir)) for p in kept)
            )
        outlier_info_list = [info for info in outlier_info_list if info[0] in spatial_outliers]

    outlier_camera_dirs = {c for _, c, _, _ in outlier_info_list}
    outlier_station_codes = {code for _, _, _, code in outlier_info_list if code}
    num_cameras = len(outlier_camera_dirs)
    num_stations = len(outlier_station_codes)
    logging.info(f"Trajectory outliers: {num_cameras} camera(s) from {num_stations} station code(s).")

    if not outlier_camera_dirs:
        return

    # For multi-station outlier groups, test whether they form a coherent
    # trajectory. If it is plausible, the split report gets a trajectory;
    # otherwise the split directory is flagged so process_event treats it as
    # a media-only report with no trajectory section.
    outlier_plausible = num_cameras >= 2 and num_stations >= 2
    if outlier_plausible:
        outlier_lines = []
        for i, obs_file in enumerate(obs_file_paths):
            if i not in inlier_set:
                content = obs_file.read_text().strip()
                if content:
                    outlier_lines.append(content)
        if len(outlier_lines) >= 2:
            tmp_obs = event_dir / f"{obs_filepath.stem}_outliers{obs_filepath.suffix}"
            tmp_obs.write_text('\n'.join(outlier_lines) + '\n', encoding='utf-8')
            try:
                outlier_info, _ = calculate_trajectory(str(tmp_obs), **metrack_opts)
                outlier_plausible = bool(outlier_info) and not _is_implausible_info(outlier_info)
                if outlier_plausible:
                    logging.info(
                        f"Outlier group forms a plausible trajectory (err={outlier_info.error:.2f} km, "
                        f"speed={outlier_info.speed:.1f} km/s, "
                        f"heights={outlier_info.start_height:.1f}-{outlier_info.end_height:.1f} km)."
                    )
                else:
                    logging.info("Outlier group does not form a plausible trajectory; separate report will be media-only.")
            except Exception as e:
                outlier_plausible = False
                logging.warning(f"Could not fit outlier group: {e}. Separate report will be media-only.")
            finally:
                tmp_obs.unlink(missing_ok=True)
    else:
        logging.info("Single-station outlier group; separate report will not contain a trajectory.")

    # Build split groups. If the outlier set triangulates into a physically
    # plausible trajectory it stays together as one event; otherwise the
    # outliers cannot belong to the same object and are split per station,
    # each getting a media-only report.
    if outlier_plausible:
        split_groups = [sorted({c for _, c, _, _ in outlier_info_list})]
    else:
        by_station = {}
        for _, cam_dir, st_name, code in outlier_info_list:
            by_station.setdefault(code or st_name, set()).add(cam_dir)
        split_groups = [sorted(cams) for _, cams in sorted(by_station.items())]
        if len(split_groups) > 1:
            logging.info(f"Outlier group is not a single plausible meteor; splitting per station into {len(split_groups)} separate reports.")

    base_time_str = date.strftime('%H%M%S')
    split_suffix = 2

    for group_dirs in split_groups:
        rel_paths = sorted(str(c.relative_to(event_dir)).replace('\\', '/') for c in group_dirs)

        # Reuse an existing split directory only if it contains exactly these
        # outlier camera paths; never append into an unrelated split.
        while True:
            candidate = event_dir.parent / f"{base_time_str}_{split_suffix}"
            if not candidate.exists():
                secondary_dir = candidate
                break
            existing_rel = sorted(
                str(p.parent.relative_to(candidate)).replace('\\', '/')
                for p in candidate.glob('*/*/event.txt')
            )
            if existing_rel == rel_paths:
                secondary_dir = candidate
                break
            split_suffix += 1
        split_suffix += 1

        group_has_trajectory = outlier_plausible and len(group_dirs) >= 2
        logging.info(f"Splitting outlier group into separate event directory: {secondary_dir} (trajectory: {group_has_trajectory})")

        copied = []
        try:
            for cam_dir in group_dirs:
                rel = cam_dir.relative_to(event_dir)
                dest = secondary_dir / rel
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(cam_dir, dest)
                copied.append(cam_dir)
                logging.info(f"Copied outlier camera dir {cam_dir} -> {dest}")
        except Exception as e:
            logging.error(f"Failed to copy outlier camera dirs to {secondary_dir}: {e}")
            shutil.rmtree(secondary_dir, ignore_errors=True)
            _exclude_outlier_cameras(event_dir, set(group_dirs))
            continue

        marker = secondary_dir / '.no_trajectory'
        if not group_has_trajectory:
            try:
                marker.touch()
            except Exception as e:
                logging.warning(f"Could not write .no_trajectory marker in {secondary_dir}: {e}")
        else:
            marker.unlink(missing_ok=True)

        try:
            process_event(
                secondary_dir, date, fast=False, all_stations=all_stations,
                use_orig_cen=use_orig_cen, infrasound_only=infrasound_only,
                verbose=verbose, min_speed=min_speed, refraction=refraction,
            )
        except Exception as e:
            logging.error(f"Secondary event processing failed for {secondary_dir}: {e}. Excluding outliers from main report instead.")
            shutil.rmtree(secondary_dir, ignore_errors=True)
            _exclude_outlier_cameras(event_dir, set(copied))
            continue

        for cam_dir in copied:
            try:
                shutil.rmtree(cam_dir)
            except Exception as e:
                logging.warning(f"Could not remove original outlier camera dir {cam_dir}: {e}")

    _rewrite_obs_to_inliers(obs_filepath, obs_file_paths, inlier_set)


def _exclude_outlier_cameras(event_dir: Path, outlier_camera_dirs: set):
    """Move rejected camera directories into event_dir/_excluded so they are kept but not shown in the main report."""
    excluded_base = event_dir / '_excluded'
    for cam_dir in sorted(outlier_camera_dirs):
        rel = cam_dir.relative_to(event_dir)
        dest = excluded_base / rel
        if dest.exists():
            dest = dest.with_name(f"{dest.name}_1")
            while dest.exists():
                dest = dest.with_name(dest.name.rsplit('_', 1)[0] + f"_{int(dest.name.rsplit('_', 1)[1]) + 1}")
        try:
            excluded_base.mkdir(exist_ok=True)
            shutil.move(str(cam_dir), str(dest))
            logging.info(f"Excluded outlier camera dir {cam_dir} -> {dest}")
        except Exception as e:
            logging.error(f"Could not exclude outlier camera dir {cam_dir}: {e}")


def _rewrite_obs_to_inliers(obs_filepath: Path, obs_file_paths: list, inlier_set: set):
    """Rewrite the main observation file so it only contains the inlier cameras."""
    try:
        with obs_filepath.open('w', encoding='utf-8') as f:
            for i, obs_file in enumerate(obs_file_paths):
                if i in inlier_set:
                    f.write(obs_file.read_text().strip() + '\n')
        logging.info(f"Rewrote main observation file without outlier cameras.")
    except Exception as e:
        logging.warning(f"Could not rewrite main observation file: {e}")


def _meteorite_darkflight_options(event_dir, darkflight_options=None, fast=False):
    """Apply forward-fragmentation defaults for a meteorite candidate.

    Explicit model/density choices still win. A scalar density is retained when
    an unusual manual options object carries one prior weight, so alignment
    with --density-priors remains valid.
    """
    if darkflight_options is None:
        return darkflight.parse_args(
            [str(event_dir), '--fragmentation-model', 'all',
             '--density', '3500,7400'],
            default_mc=0 if fast else 300)
    options = argparse.Namespace(**vars(darkflight_options))
    if not getattr(options, 'fragmentation_model', None):
        options.fragmentation_model = ['all']
    elif isinstance(options.fragmentation_model, str):
        options.fragmentation_model = [options.fragmentation_model]
    if getattr(options, 'density', None) is None:
        priors = getattr(options, 'density_priors', None)
        options.density = ([3500., 7400.]
                           if priors is None or len(priors) == 2
                           else [3500.] * len(priors))
    return options


def _run_darkflight(event_dir, darkflight_options=None, analysis_results=None, fast=False):
    """Use the standalone parser/dispatcher and refresh only dark-flight report products."""
    if not DARKFLIGHT_AVAILABLE:
        raise RuntimeError('darkflight.py is unavailable')
    event_dir = Path(event_dir).resolve()
    options = darkflight_options
    if options is None:
        options = darkflight.parse_args([str(event_dir)], default_mc=0 if fast else 300)
    options = argparse.Namespace(**{**vars(options), 'event_dir': str(event_dir)})
    lang_files = {}
    for lang in SUPPORTED_LANGS:
        file_prefix = '' if lang == DEFAULT_LANG else f'{lang}_'
        lt = dict(load_translations(lang))
        lt['dec_sep'] = ',' if lang != 'en' else '.'
        lt['plotly_locale'] = 'no' if lang == 'nb' else lang
        lang_files[file_prefix] = lt
    df_results = darkflight.run_from_args(options, analysis_results=analysis_results,
                                         lang_files=lang_files)
    if options.fragmentation_model and options.fragmentation_output is not None:
        return df_results
    # Convert the fall-area map to jpg per language
    for lang in SUPPORTED_LANGS:
        file_prefix = '' if lang == DEFAULT_LANG else f'{lang}_'
        svg_path = event_dir / f'{file_prefix}map_darkflight.svg'
        if svg_path.exists():
            svg_to_jpg(svg_path, event_dir / f'{file_prefix}map_darkflight.jpg',
                       Config.SVG_DARKFLIGHT_DPI)
        bright_svg = event_dir / f'{file_prefix}map_darkflight_bright.svg'
        if bright_svg.exists():
            svg_to_jpg(bright_svg,
                       event_dir / f'{file_prefix}map_darkflight_bright.jpg',
                       Config.SVG_BRIGHT_DPI)
    if (not options.fragmentation_model and df_results
            and df_results.get('scenarios')):
        _append_darkflight_table(event_dir, df_results, SUPPORTED_LANGS, DEFAULT_LANG)
    return df_results


def _run_darkflight_only(event_dir, darkflight_options):
    """Read existing fit products under the normal event lock, without reprocessing."""
    event_dir = Path(event_dir).resolve()
    with (event_dir / '.process_event.lock').open('a') as lock:
        logging.info('Waiting for event lock before dark-flight-only simulation...')
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        logging.info('Event lock acquired; running dark-flight-only simulation.')
        if (event_dir / '.no_trajectory').exists():
            raise ValueError('Event is marked .no_trajectory; cannot run dark flight')
        if not any(event_dir.glob('obs_*.res')) or not (event_dir / '_fbspd_plot_data.pkl').is_file():
            raise FileNotFoundError('Dark-flight-only mode requires obs_*.res and '
                                    '_fbspd_plot_data.pkl; reprocess the event first')
        res = _run_darkflight(event_dir, darkflight_options)
        _export_event_json(event_dir)
        return res


def process_event(event_dir: Path, date: datetime.datetime, fast: bool = False, all_stations: bool = False, use_orig_cen: bool = False, infrasound_only: bool = False, verbose: bool = False, force_plots: bool = False, min_speed: float = None, nosplit: bool = False, darkflight_options=None, refraction: bool = True):
    """Main processing logic for a meteor event."""
    logging.info(f"Processing event in directory: {event_dir}")
    if nosplit:
        all_stations = True
        logging.info("--nosplit enabled: all observations stay in this event.")
    obs_filename = f"obs_{date.strftime('%Y-%m-%d_%H:%M:%S')}.txt"
    obs_filepath = event_dir / obs_filename
    res_filename = obs_filepath.with_suffix('.res')

    if infrasound_only:
        logging.info("--- INFRASOUND MODE: Skipping pre-processing and running only infrasound fit. ---")
        original_cwd = Path.cwd()
        infra_fit = None
        try:
            os.chdir(event_dir)
        except Exception as e:
            logging.error(f"Failed to change directory to {event_dir}: {e}")
            return

        try:
            infra_files = list(event_dir.glob('*/cam*/infra.txt'))
            if len(infra_files) >= 3:
                _fetch_infra_wind_profiles(event_dir, date.timestamp())
                infra_out = event_dir / 'infra_fit.json'
                infra_report = event_dir / 'infra_fit_report.txt'
                cmd = [
                    sys.executable,
                    str(Config.BIN_DIR / 'infra_fit.py'),
                    str(event_dir),
                    '--output', str(infra_out),
                    '--report', str(infra_report),
                ]
                if verbose:
                    cmd.append('--verbose')
                if verbose:
                    env = os.environ.copy()
                    env.setdefault('OMP_NUM_THREADS', '1')
                    env.setdefault('OPENBLAS_NUM_THREADS', '1')
                    env.setdefault('MKL_NUM_THREADS', '1')
                    env.setdefault('NUMEXPR_NUM_THREADS', '1')
                    p = subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
                    try:
                        if p.stdout is not None:
                            for line in p.stdout:
                                try:
                                    print(line, end='')
                                except Exception:
                                    pass
                    finally:
                        proc = p.wait()
                    class _R:
                        pass
                    rr = _R()
                    rr.returncode = int(proc)
                    proc = rr
                else:
                    env = os.environ.copy()
                    env.setdefault('OMP_NUM_THREADS', '1')
                    env.setdefault('OPENBLAS_NUM_THREADS', '1')
                    env.setdefault('MKL_NUM_THREADS', '1')
                    env.setdefault('NUMEXPR_NUM_THREADS', '1')
                    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)

                if proc.returncode != 0:
                    if verbose:
                        logging.warning(
                            "Infrasound fit failed. "
                            f"returncode={proc.returncode}"
                        )
                    else:
                        stderr_snip = (proc.stderr or '').strip()[:400]
                        stdout_snip = (proc.stdout or '').strip()[:400]
                        logging.warning(
                            "Infrasound fit failed. "
                            f"returncode={proc.returncode} stdout={stdout_snip} stderr={stderr_snip}"
                        )
                    if infra_report.exists():
                        logging.warning(f"Infrasound fit report: {infra_report}")
                else:
                    logging.info(f"Infrasound fit JSON: {infra_out}")
                    if infra_report.exists():
                        logging.info(f"Infrasound fit report: {infra_report}")
                    try:
                        infra_fit = json.loads(infra_out.read_text(encoding='utf-8'))
                    except Exception:
                        infra_fit = None
            else:
                logging.info("No/insufficient infra.txt files found (need >=3). Skipping infrasound fit.")
        except Exception as e:
            logging.warning(f"Infrasound fit step failed: {e}", exc_info=True)

        # Regenerate maps (best-effort) using existing obs_*.txt and metrack trajectory solve.
        try:
            if not obs_filepath.exists():
                logging.warning(f"Observation file not found, cannot regenerate maps: {obs_filepath}")
                return

            metrack_opts = {
                'timestamp': date.timestamp(),
                'optimize': True,
                'use_ransac': True,
                'seed': 0,
                'ransac_threshold': 1.0,
                'ransac_iterations': 10,
                'ransac_runs': 100,
                'debug_ransac': False,
                'all_in_tolerance': 1.0,
                'min_speed': min_speed,
            }

            metrack_info, metrack_plot_data = calculate_trajectory(str(obs_filepath), **metrack_opts)
            if not metrack_plot_data:
                raise ValueError('Metrack calculation returned no plot data')

            for lang in SUPPORTED_LANGS:
                translations = load_translations(lang)
                file_prefix = '' if lang == DEFAULT_LANG else f'{lang}_'

                plot_opts = {
                    'doplot': 'save',
                    'interactive': True,
                    'autoborders': True,
                    'azonly': False,
                    'mapres': 'i'
                }

                infra_fit_for_maps, infra_pick_reason = _pick_infra_fit_for_mapping(infra_fit)
                if infra_fit_for_maps and 'lat' in infra_fit_for_maps and 'lon' in infra_fit_for_maps:
                    try:
                        elev_km = float(infra_fit_for_maps.get('elev_m', 0.0)) / 1000.0
                        if 5.0 <= elev_km <= 80.0:
                            if infra_pick_reason and infra_pick_reason != 'primary':
                                logging.info(
                                    f"Infrasound fit elevation out of range; using {infra_pick_reason} for map marker. "
                                    f"elev_km={elev_km:.3f}"
                                )
                            extra_markers = []
                            extra_markers.append({
                                'kind': 'infra_source',
                                'lat': float(infra_fit_for_maps['lat']),
                                'lon': float(infra_fit_for_maps['lon']),
                                'elev_m': float(infra_fit_for_maps.get('elev_m', 0.0)),
                                'label': (lambda _t0: (translations.get('infrasound_source', 'Infrasound source') + (f" {_t0}" if _t0 else "")))(
                                    (datetime.datetime.fromtimestamp(float(infra_fit_for_maps.get('t0_unix')), tz=datetime.timezone.utc).strftime('%H:%M:%S')
                                     if infra_fit_for_maps.get('t0_unix') is not None else "")
                                ),
                                'color': '#006400',
                                'label_color': 'black',
                                'symbol': 'o',
                                'plotly_symbol': 'circle',
                                'size': 7,
                                'drop_to_ground': True,
                            })

                            infra_sites = infra_fit.get('stations_all') or infra_fit.get('stations') or []
                            for st in infra_sites:
                                try:
                                    st_code = str(st.get('code', '')).strip()
                                    st_name = str(st.get('station', '')).strip()
                                    st_label = st_code or st_name
                                    is_inlier = bool(st.get('is_inlier', True))
                                    extra_markers.append({
                                        'kind': 'infra_detection',
                                        'lat': float(st.get('lat')),
                                        'lon': float(st.get('lon')),
                                        'elev_m': float(st.get('elev_m', 0.0)),
                                        'label': st_label,
                                        'color': '#006400' if is_inlier else '#777777',
                                        'label_color': '#006400' if is_inlier else '#777777',
                                        'symbol': '^' if is_inlier else 'o',
                                        'plotly_symbol': 'triangle-up' if is_inlier else 'circle',
                                        'size': 5 if is_inlier else 4,
                                        'drop_to_ground': False,
                                        'opacity': 0.9 if is_inlier else 0.55,
                                    })
                                except Exception:
                                    continue

                            plot_opts['extra_markers'] = extra_markers

                            paths = []
                            for ring in ((infra_fit.get('isochrones') if isinstance(infra_fit, dict) else None) or (infra_fit_for_maps.get('isochrones') or [])):
                                try:
                                    paths.append({
                                        'label': f"Isochrone {ring.get('code','')}",
                                        'color': '#006400',
                                        'lats': ring.get('lats'),
                                        'lons': ring.get('lons'),
                                        'elev_km': float(ring.get('alt_km', elev_km)),
                                        'station_lat': ring.get('station_lat'),
                                        'station_lon': ring.get('station_lon'),
                                        'station_elev_m': ring.get('station_elev_m'),
                                    })
                                except Exception:
                                    continue
                            if paths:
                                plot_opts['extra_paths'] = paths
                    except Exception:
                        pass

                generate_metrack_plots(metrack_info, metrack_plot_data, plot_opts, translations=translations, output_prefix=file_prefix)

                for svg_name in ["height.svg", "map.svg"]:
                    svg_path = event_dir / f"{file_prefix}{svg_name}"
                    if svg_path.exists():
                        svg_to_jpg(svg_path, svg_path.with_suffix('.jpg'), Config.SVG_MAP_DPI)
        except Exception as e:
            logging.warning(f"Failed to regenerate maps in --infrasound mode: {e}", exc_info=True)
        finally:
            _export_event_json(event_dir)
            try:
                os.chdir(original_cwd)
            except Exception:
                pass
        return
    
    if not fast:
        # Run process.py for all station event.txt files (bounded parallelism)
        report_script = Config.BIN_DIR / 'process.py'
        event_files = sorted(event_dir.glob('*/*/event.txt'))
        
        if not event_files:
            logging.warning("No station event.txt files found. Skipping process.py.")

        max_jobs = 2
        try:
            max_jobs = int(os.environ.get('NMN_PROCESS_PY_JOBS', '2'))
        except Exception:
            max_jobs = 2
        if max_jobs < 1:
            max_jobs = 1

        _JOB_TIMEOUT_SECONDS = 1800  # 30 minutes per process.py job
        pending = list(event_files)
        running = []  # (proc, log_file, start_time)
        if pending:
            logging.info(f"Running station processing jobs with up to {max_jobs} parallel processes...")

        while pending or running:
            while pending and len(running) < max_jobs:
                event_file = pending.pop(0)
                report_log = event_file.parent / 'report.log'
                # Ensure we have a valid Python executable (PHP may not set sys.executable)
                python_exe = sys.executable if sys.executable else '/usr/bin/python3'
                report_cmd = [python_exe, str(report_script), str(event_file)]
                logging.info(f"--- Spawning {report_script.name} for {event_file} ---")
                logging.info(f"Spawn details: exe={python_exe} (sys.executable={sys.executable}), script={report_script}, cwd={event_file.parent}")
                logging.info(f"Spawn details: report_log={report_log}, parent exists={event_file.parent.exists()}")
                try:
                    log_file = report_log.open('w')
                    logging.info(f"Log file opened: {report_log}")
                    proc = subprocess.Popen(
                        report_cmd,
                        cwd=str(event_file.parent),
                        stdout=log_file,
                        stderr=log_file,
                    )
                    running.append((proc, log_file, time.monotonic()))
                    time.sleep(1)
                except Exception as e:
                    import traceback
                    logging.error(f"Failed to spawn process.py for {event_file}: {type(e).__name__}: {e}")
                    logging.error(f"Command was: {' '.join(report_cmd)}")
                    logging.error(f"CWD was: {event_file.parent}")
                    logging.error(f"Report log path: {report_log}")
                    logging.error(f"sys.executable type: {type(sys.executable)}, value: {repr(sys.executable)}")
                    logging.error(f"report_script type: {type(report_script)}, value: {repr(str(report_script))}")
                    logging.error(f"event_file type: {type(event_file)}, value: {repr(str(event_file))}")
                    logging.error(f"Exception traceback: {traceback.format_exc()}")

            still_running = []
            for proc, log_file, start_time in running:
                rc = proc.poll()
                if rc is None:
                    elapsed = time.monotonic() - start_time
                    if elapsed > _JOB_TIMEOUT_SECONDS:
                        logging.error(f"process.py job (pid {proc.pid}) timed out after {elapsed:.0f}s. Terminating.")
                        try:
                            proc.terminate()
                            proc.wait(timeout=10)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                        try:
                            log_file.close()
                        except Exception:
                            pass
                    else:
                        still_running.append((proc, log_file, start_time))
                    continue

                try:
                    log_file.close()
                except Exception:
                    pass

                try:
                    job_path = proc.args[-1] if isinstance(proc.args, (list, tuple)) and len(proc.args) > 1 else str(proc.args)
                except Exception:
                    job_path = '<unknown>'

                if rc == 0:
                    logging.info(f"Job for {job_path} finished successfully (exit code 0).")
                elif rc == 1:
                    logging.info(f"Job for {job_path} was discarded (exit code 1).")
                else:
                    logging.warning(f"Job for {job_path} failed with exit code {rc}.")

            running = still_running
            if running:
                time.sleep(1)

        if event_files:
            logging.info("All station processing jobs finished.")
    else:
        # --fast mode: Skip process.py (station video/classification)
        logging.info("--- FAST MODE: Skipping process.py (station video/classification). ---")

    # --- CRITICAL FIX: Ensure centroid2.txt exists for ALL stations ---
    # In reprocessing mode (or if files were deleted), these might be missing.
    # We iterate all subdirectories that look like station folders and regenerate them.
    # This also ensures we have the option to use centroid2.txt even if requested to use orig.
    logging.info("Ensuring centroid2.txt exists for all stations...")
    for station_dir in event_dir.glob('*/*/'):
        if (station_dir / 'event.txt').exists():
             try:
                 create_centroid_file(station_dir)
             except Exception as e:
                 logging.error(f"Failed to generate centroid2.txt in {station_dir}: {e}", exc_info=True)
    # -----------------------------------------------------------------

    station_codes, station_name_to_code = set(), {}
    obs_file_paths = []
    try:
        with obs_filepath.open('w', encoding='utf-8') as outfile:
            for obs_file in sorted(event_dir.glob('*/*/*[0-9][0-9].txt')):
                content = obs_file.read_text().strip()
                if not content:
                    continue

                outfile.write(content + '\n')
                obs_file_paths.append(obs_file)
                station_dir_name = obs_file.relative_to(event_dir).parts[0]
                try:
                    code = content.split()[12]
                    station_codes.add(code)
                    if station_dir_name not in station_name_to_code:
                        station_name_to_code[station_dir_name] = code
                except IndexError:
                    logging.warning(f"Could not parse station code from {obs_file}")
                    continue
    except Exception as e:
        logging.error(f"Failed to create observation file {obs_filepath}: {e}")
        return

    original_cwd = Path.cwd()
    try:
        os.chdir(event_dir)
    except Exception as e:
        logging.error(f"Failed to change directory to {event_dir}: {e}")
        return
        
    logging.info(f"Changed working directory to: {event_dir}")
    try:
        p = Path('index.php')
        if p.exists() and not p.is_symlink():
            p.unlink()
        if not p.exists():
            p.symlink_to('../../report.php')
    except OSError as e:
        logging.warning(f"Could not create symlink index.php: {e}")

    # Split-event siblings flagged with .no_trajectory contain detections that
    # were ejected from the parent event's fit but do not form a physically
    # plausible trajectory themselves; render them as media-only reports.
    no_trajectory = (event_dir / '.no_trajectory').exists()
    is_multistation = len(station_codes) > 1 and not no_trajectory
    if no_trajectory:
        # Remove stale trajectory artifacts left by an earlier run so the
        # media-only report does not present a wrong trajectory.
        stale_patterns = (
            'obs_*.res', 'obs_*.kml', 'orbit.*', 'map.*', 'height.*', 'spd_acc.*', 'posvstime.*',
            'tables.html', '*_map.*', '*_orbit.*', '*_height.*', '*_spd_acc.*', '*_posvstime.*',
            '*_tables.html', '_fbspd_plot_data.pkl', '_metrack_plot_data.pkl',
            'location.txt', 'darkflight.*', 'darkflight_map3d.html', '*_darkflight_map3d.html', 'map_darkflight.*', '*_map_darkflight.*',
            '*_darkflight_table.html',
        )
        for pattern in stale_patterns:
            for artifact in event_dir.glob(pattern):
                try:
                    artifact.unlink()
                except Exception:
                    pass
    analysis_results = {}

    if is_multistation:
        try:
            logging.info(f"Multi-station event ({len(station_codes)} stations). Performing core analysis...")
            
            metrack_opts = {
                'timestamp': date.timestamp(),
                'optimize': True,
                'use_ransac': not all_stations, # Disable RANSAC if all_stations is True
                'seed': 0,
                'ransac_threshold': 1.0,
                'ransac_iterations': 10,
                'ransac_runs': 100,
                'debug_ransac': False,
                'all_in_tolerance': 1.0,
                'min_speed': min_speed,
                'refraction': refraction,
            }
            fbspd_opts = {'debug': True, 'seed': 0, 'min_speed': min_speed,
                          'refraction': refraction}
            
            metrack_info, metrack_plot_data = calculate_trajectory(str(obs_filepath), **metrack_opts)
            if not metrack_plot_data: raise ValueError("Metrack calculation returned no plot data.")
            
            write_res_file(metrack_plot_data['track_start'], metrack_plot_data['track_end'],
                           metrack_plot_data['cross_pos_inliers'], metrack_plot_data['inlier_obs_data'], str(obs_filepath))
            
            resdat = readres(str(res_filename))
            if not resdat: raise ValueError("readres() failed or returned no data.")
                
            fb2kml(str(res_filename))

            if not nosplit:
                _maybe_split_event_outliers(
                    event_dir, date, obs_filepath, obs_file_paths,
                    metrack_info, metrack_plot_data, station_name_to_code,
                    metrack_opts, all_stations, use_orig_cen,
                    infrasound_only, verbose, min_speed, spatial_only=True,
                    refraction=refraction,
                )

            inlier_codes = set(metrack_info.inlier_stations)
            
            # Use original centroid.txt if flag is set, otherwise default to centroid2.txt
            target_centroid_file = 'centroid.txt' if use_orig_cen else 'centroid2.txt'
            if use_orig_cen:
                logging.info("Option --origcen selected: Using original 'centroid.txt' for speed profile analysis.")
            
            # Note: station_name_to_code maps 'dir_name' -> 'STATION_CODE'.
            # metrack returns 'STATION_CODE'.
            # p.parts[-3] gives us the directory name of the station (e.g. 'osl').
            # We must map that dir name to a code to check against inlier_codes.
            centroid_files = [str(p) for p in event_dir.glob(f'*/*/{target_centroid_file}') 
                              if station_name_to_code.get(p.parts[-3]) in inlier_codes]

            entry_speed = None
            fbspd_results = None
            fbspd_plot_data = None
            try:
                fbspd_results, fbspd_plot_data = calculate_speed_profile(
                    str(res_filename), centroid_files, str(obs_filepath), **fbspd_opts
                )
                if fbspd_results and 'initial_speed' in fbspd_results:
                    entry_speed = fbspd_results['initial_speed']
                else:
                    logging.warning("FBSPD calculation returned no results. Continuing without speed profile.")
            except Exception as e:
                logging.warning(f"FBSPD calculation failed. Continuing without speed profile: {e}", exc_info=True)

            # A camera can be a timing outlier without being a spatial one:
            # an unrelated meteor observed seconds earlier/later still yields
            # a geometrically fine trajectory fit (two stations always
            # intersect), but its fragment cannot share the time axis and the
            # speed-profile fit flags it. Split only the offending centroid
            # source; other cameras at the same station may be valid.
            worst_code = fbspd_plot_data.get('worst_station_code') if fbspd_plot_data else None
            worst_source_index = fbspd_plot_data.get('worst_source_index') if fbspd_plot_data else None
            if nosplit and worst_code:
                logging.info(f"Timing-outlier source '{worst_code}' detected, but --nosplit keeps it in this event.")
                fbspd_plot_data.update({
                    'worst_station_idx': None,
                    'worst_station_code': None,
                    'worst_source_index': None,
                })
            elif worst_code:
                outlier_camera_dirs = set()
                if worst_source_index is not None:
                    try:
                        outlier_camera_dirs.add(Path(centroid_files[int(worst_source_index)]).parent)
                    except (IndexError, TypeError, ValueError):
                        logging.warning(f"Invalid timing-outlier source index {worst_source_index}; falling back to station code.")
                if not outlier_camera_dirs:
                    outlier_camera_dirs = {
                        p.parent for p in obs_file_paths
                        if station_name_to_code.get(p.relative_to(event_dir).parts[0]) == worst_code
                    }
                unreliable_dirs = {}
                for cam_dir in outlier_camera_dirs:
                    jump = _coordinate_mapping_jump(cam_dir)
                    if jump:
                        unreliable_dirs[cam_dir] = jump
                if unreliable_dirs:
                    desc = ', '.join(
                        f"{p.relative_to(event_dir)} ({coord_step:.2f} deg / {pixel_step:.1f} px)"
                        for p, (pixel_step, coord_step) in sorted(unreliable_dirs.items())
                    )
                    logging.info(f"Timing-outlier source '{worst_code}' has inconsistent pixel-to-coordinate jumps; keeping: {desc}")
                    outlier_camera_dirs -= set(unreliable_dirs)
                if not outlier_camera_dirs:
                    fbspd_plot_data.update({
                        'worst_station_idx': None,
                        'worst_station_code': None,
                        'worst_source_index': None,
                    })
                else:
                    forced_inlier = [i for i, p in enumerate(obs_file_paths)
                                     if p.parent not in outlier_camera_dirs]
                    if 0 < len(forced_inlier) < len(obs_file_paths):
                        outlier_desc = ', '.join(str(p.relative_to(event_dir)) for p in sorted(outlier_camera_dirs))
                        logging.info(f"Timing-outlier source '{worst_code}' ({outlier_desc}) detected by speed profile; splitting it into a separate event.")
                        _maybe_split_event_outliers(
                            event_dir, date, obs_filepath, obs_file_paths,
                            metrack_info, {'inlier_indices': forced_inlier},
                            station_name_to_code, metrack_opts, all_stations,
                            use_orig_cen, infrasound_only, verbose, min_speed,
                            refraction=refraction,
                        )
                        ti, tp = calculate_trajectory(str(obs_filepath), **metrack_opts)
                        metrack_info, metrack_plot_data = ti, tp
                        if tp:
                            write_res_file(tp['track_start'], tp['track_end'],
                                           tp['cross_pos_inliers'], tp['inlier_obs_data'], str(obs_filepath))
                            resdat = readres(str(res_filename))
                            fb2kml(str(res_filename))
                        else:
                            # Inlier set can no longer triangulate (e.g. only
                            # same-station cameras remain): downgrade to a
                            # media-only event and drop the artifacts computed
                            # from the mixed-meteor data.
                            try:
                                (event_dir / '.no_trajectory').touch()
                            except OSError:
                                pass
                            for pattern in ('obs_*.res', 'obs_*.kml', 'orbit.*', 'map.*',
                                            'height.*', 'spd_acc.*', 'posvstime.*',
                                            '*_map.*', '*_orbit.*', '*_height.*',
                                            '*_spd_acc.*', '*_posvstime.*',
                                            'tables.html', '*_tables.html',
                                            'location.txt'):
                                for artifact in event_dir.glob(pattern):
                                    try:
                                        artifact.unlink()
                                    except OSError:
                                        pass
                            raise ValueError("Inlier-only trajectory fit failed; downgrading to media-only event.")

            az, alt = calc_azalt(resdat.lat1[0], resdat.long1[0], resdat.height[0], resdat.lat1[1], resdat.long1[1], resdat.height[1])
            placename = get_location_from_coords(resdat.lat1[1], resdat.long1[1])
            if placename: 
                try: Path('location.txt').write_text(placename, encoding='utf-8')
                except OSError as e: logging.warning(f"Could not write location.txt: {e}")
            
            # --- Core Analysis Data Storage ---
            orbit_data_base = {'valid': False, 'entry_speed': entry_speed, 'az': az, 'alt': alt}
            if entry_speed is not None and entry_speed > 9.8:
                # Capture the raw shower name (likely in default language/Norwegian)
                ra, dec, (rp, ecc, inc, lnode, argp, m0, t0), raw_shower_name, _, valid = orbit(
                    True, entry_speed, 0, str(res_filename), date.strftime('%Y-%m-%d'), date.strftime('%H:%M:%S'), doplot=''
                )
                orbit_data_base.update({'ra': ra, 'dec': dec, 'rp': rp, 'ecc': ecc, 'inc': inc, 
                                   'lnode': lnode, 'argp': argp, 'm0': m0, 't0': t0,
                                   'showername': raw_shower_name, # Store the raw name
                                   'valid': valid})

            analysis_results = {
                'metrack_info': metrack_info, 'metrack_plot_data': metrack_plot_data, 'fbspd_plot_data': fbspd_plot_data,
                'orbit_data': orbit_data_base,
                'resdat': resdat, 
                'placename': placename,
                'first_run': not any(p.name.endswith('map.jpg') for p in event_dir.glob('*.jpg'))
            }

            # Write plot_data caches for future per-language tools
            import pickle as _pickle
            for _cache_path, _obj in [
                (event_dir / '_metrack_plot_data.pkl', (metrack_info, metrack_plot_data)),
                (event_dir / '_fbspd_plot_data.pkl',   (fbspd_results, fbspd_plot_data)),
            ]:
                try:
                    with _cache_path.open('wb') as _f:
                        _pickle.dump(_obj, _f)
                except Exception as _e:
                    logging.warning(f"Could not write plot_data cache {_cache_path.name}: {_e}")

            logging.info("Core analysis successful.")

        except Exception as e:
            logging.error(f"Core analysis failed: {e}", exc_info=True)
            is_multistation = False
    else:
        logging.info("Single-station event. Skipping core analysis.")


    # --- Language-specific output generation loop ---
    
    # 1. Build a Reverse Lookup Map (Name -> Code) using the default language (nb)
    #    This handles cases where orbit() returns a localized name (e.g. "Leonidene") instead of a code.
    nb_translations = load_translations('nb')
    name_to_code = {}
    if 'showers' in nb_translations:
        for code, name in nb_translations['showers'].items():
            name_to_code[name.lower()] = code

    # --- PLOTTING OPERATIONS - Process Pool Approach ---
    # Each language gets its own process to avoid matplotlib/SPICE conflicts
    # Extract only picklable data from analysis_results
    
    plot_data = None
    if is_multistation and analysis_results:
        orbit_data = analysis_results.get('orbit_data', {})
        # Extract data for plots - numpy arrays and simple objects are picklable
        # But we must convert ephem.Angle objects to floats first
        metrack_info = analysis_results.get('metrack_info')
        metrack_plot_data = analysis_results.get('metrack_plot_data')
        fbspd_plot_data = analysis_results.get('fbspd_plot_data')
        
        # Convert any ephem.Angle objects to floats for pickling
        metrack_info = _convert_ephem_angles(metrack_info) if metrack_info else None
        metrack_plot_data = _convert_ephem_angles(metrack_plot_data) if metrack_plot_data else None
        fbspd_plot_data = _convert_ephem_angles(fbspd_plot_data) if fbspd_plot_data else None
        
        plot_data = {
            'orbit': {
                'valid': orbit_data.get('valid', False),
                'entry_speed': orbit_data.get('entry_speed'),
                'showername': orbit_data.get('showername', ''),
                'az': orbit_data.get('az', 0),
                'alt': orbit_data.get('alt', 0),
                'ra': orbit_data.get('ra', 0),
                'dec': orbit_data.get('dec', 0),
                'rp': orbit_data.get('rp', 0),
                'ecc': orbit_data.get('ecc', 0),
                'inc': orbit_data.get('inc', 0),
                'lnode': orbit_data.get('lnode', 0),
                'argp': orbit_data.get('argp', 0),
                'm0': orbit_data.get('m0', 0),
                't0': orbit_data.get('t0', 0),
            },
            'metrack_info': metrack_info,
            'metrack_plot_data': metrack_plot_data,
            'fbspd_plot_data': fbspd_plot_data,
            'resdat': str(res_filename),
            'date_str': date.strftime('%Y-%m-%d'),
            'time_str': date.strftime('%H:%M:%S'),
            'event_dir': str(event_dir),
            'placename': analysis_results.get('placename', '') if isinstance(analysis_results, dict) else '',
        }
    
    # Run all languages in parallel with process pool
    orbit_data_by_lang = {}
    if not plot_data:
        # Single-station event: just generate station HTML reports
        for lang in SUPPORTED_LANGS:
            try:
                translations = load_translations(lang)
                file_prefix = '' if lang == DEFAULT_LANG else f'{lang}_'
                generate_station_html_report(event_dir / f"{file_prefix}stations.html", event_dir, translations, file_prefix)
                logging.info(f"Generated station report for language: [{lang}]")
            except Exception as e:
                logging.error(f"Failed to generate station report for language '{lang}': {e}")
    else:
        # Pre-download cartopy shapefiles in the main process before spawning parallel workers.
        # Without this, concurrent workers race to download the same zips and corrupt each other's cache.
        try:
            import cartopy.feature as _cfeature
            for _feat in [_cfeature.COASTLINE, _cfeature.BORDERS, _cfeature.LAND]:
                _ = _feat.geometries()
        except Exception:
            pass

        # Use 3 workers - optimal balance for 5 languages (3+2 batches)
        with ProcessPoolExecutor(max_workers=min(len(SUPPORTED_LANGS), 3)) as executor:
            futures = {
                executor.submit(
                    _generate_language_in_process,
                    lang, str(event_dir), name_to_code, plot_data, force_plots
                ): lang for lang in SUPPORTED_LANGS
            }
            for future in as_completed(futures):
                lang, error, orbit_data = future.result()
                if error:
                    logging.error(f"Failed to generate output for language '{lang}': {error}")
                else:
                    logging.info(f"Successfully completed language: [{lang}]")
                    if orbit_data:
                        orbit_data_by_lang[lang] = orbit_data
    
    # Run orbit plots sequentially in main process (avoids SPICE lock contention).
    # The orbit geometry is language-independent, so render once with placeholder
    # tokens and substitute translated strings for each language. This avoids
    # re-executing SPICE for every language.
    if is_multistation and analysis_results and plot_data:
        res_filename = plot_data['resdat']
        date_str = plot_data['date_str']
        time_str = plot_data['time_str']
        template_translations = _make_template_translations(load_translations(DEFAULT_LANG))

        template_orbit_data = orbit_data_by_lang.get(DEFAULT_LANG, plot_data['orbit'])
        if template_orbit_data.get('valid'):
            logging.info("Generating orbit plot template")
            try:
                orbit(True, template_orbit_data['entry_speed'], 0, res_filename,
                      date_str, time_str, 'save',
                      interactive=True, translations=template_translations,
                      output_prefix='_template_orbit_')
            except Exception as e:
                logging.warning(f"Failed to generate orbit plot template: {e}")

            template_svg = event_dir / '_template_orbit_orbit.svg'
            template_html = event_dir / '_template_orbit_orbit.html'

            for lang in SUPPORTED_LANGS:
                try:
                    translations = load_translations(lang)
                    file_prefix = '' if lang == DEFAULT_LANG else f'{lang}_'
                    current_orbit_data = orbit_data_by_lang.get(lang, {'valid': False})
                    if not current_orbit_data.get('valid'):
                        continue

                    logging.info(f"Generating orbit plot for language: [{lang}]")
                    lang_map = _collect_leaf_translations(translations)

                    svg_path = event_dir / f"{file_prefix}orbit.svg"
                    if template_svg.exists():
                        svg_text = template_svg.read_text(encoding='utf-8')
                        svg_path.write_text(
                            _apply_translations_to_text(svg_text, lang_map, is_html=False),
                            encoding='utf-8'
                        )
                        svg_to_jpg(svg_path, svg_path.with_suffix('.jpg'), Config.SVG_ORBIT_DPI)

                    html_path = event_dir / f"{file_prefix}orbit.html"
                    if template_html.exists():
                        html_text = template_html.read_text(encoding='utf-8')
                        html_path.write_text(
                            _apply_translations_to_text(html_text, lang_map, is_html=True),
                            encoding='utf-8'
                        )
                except Exception as e:
                    logging.warning(f"Failed to generate orbit plot for {lang}: {e}")

            # Clean up the temporary language-independent template files.
            try:
                if template_svg.exists():
                    template_svg.unlink()
                if template_html.exists():
                    template_html.unlink()
            except Exception as e:
                logging.warning(f"Could not remove orbit template files: {e}")
    
    # Generate triangulation HTML reports sequentially (needs resdat which isn't picklable)
    if is_multistation and analysis_results and plot_data:
        resdat = analysis_results.get('resdat')
        placename = analysis_results.get('placename', '')
        if resdat:
            for lang in SUPPORTED_LANGS:
                try:
                    translations = load_translations(lang)
                    file_prefix = '' if lang == DEFAULT_LANG else f'{lang}_'
                    current_orbit_data = orbit_data_by_lang.get(lang, {'valid': False})
                    if current_orbit_data:
                        generate_triangulation_html_report(
                            event_dir / f"{file_prefix}tables.html",
                            resdat,
                            current_orbit_data,
                            placename,
                            translations, lang
                        )
                except Exception as e:
                    logging.warning(f"Failed to generate triangulation HTML for {lang}: {e}")

    if is_multistation and analysis_results:
        if WINDPROFILE_AVAILABLE:
            try:
                end_height_km = analysis_results['resdat'].height[1]
                if 10 <= end_height_km <= 40:
                    wind_csv_path = event_dir / "wind_profile.csv"
                    success = False
                    matched_time = None
                    
                    logging.info(f"End altitude {end_height_km:.1f} km is between 10-40 km. Fetching wind profile.")
                    end_lat = analysis_results['resdat'].lat1[1]
                    end_lon = analysis_results['resdat'].long1[1]
                    event_timestamp = date.timestamp()
                    
                    success, matched_time = windprofile.get_wind_profile(
                        end_lat, 
                        end_lon, 
                        event_timestamp, 
                        str(wind_csv_path)
                    )

                    if success:
                        if not fast:
                            logging.info(f"Successfully fetched wind data for {matched_time}")
                        
                        for lang in SUPPORTED_LANGS:
                            translations = load_translations(lang)
                            file_prefix = '' if lang == DEFAULT_LANG else f'{lang}_'
                            
                            windprofile.generate_wind_plot(
                                str(wind_csv_path), 
                                translations, 
                                matched_time, 
                                file_prefix
                            )
                            
                            svg_path = event_dir / f"{file_prefix}wind_profile.svg"
                            if svg_path.exists():
                                svg_to_jpg(svg_path, svg_path.with_suffix('.jpg'), Config.SVG_DEFAULT_DPI)
                            else:
                                logging.warning(f"Wind profile SVG not found: {svg_path}")
                    elif not fast:
                        logging.warning("Failed to get wind profile data.")
                else:
                    logging.info(f"End altitude {end_height_km:.1f} km is outside 10-40 km range. Skipping wind profile.")

            except Exception as e:
                logging.error(f"Failed to generate wind profile: {e}", exc_info=True)

        # --- Dark flight simulation (needs end height <= 40 km) ---
        if DARKFLIGHT_AVAILABLE:
            try:
                end_height_km = analysis_results['resdat'].height[1]
                if end_height_km <= 40:
                    darkflight_options = _meteorite_darkflight_options(
                        event_dir, darkflight_options, fast=fast)
                    densities = (darkflight_options.density
                                 if isinstance(darkflight_options.density, list)
                                 else [darkflight_options.density])
                    logging.info(
                        "Running meteorite-candidate forward fragmentation "
                        f"(end height {end_height_km:.1f} km, models "
                        f"{','.join(darkflight_options.fragmentation_model)}, "
                        f"densities {','.join(map(str, densities))} kg/m3)...")
                    _run_darkflight(event_dir, darkflight_options,
                                    analysis_results, fast=fast)
                elif (darkflight_options is not None
                      and darkflight_options.fragmentation_model):
                    logging.info(f"Running dark flight simulation (end height {end_height_km:.1f} km)...")
                    _run_darkflight(event_dir, darkflight_options, analysis_results, fast=fast)
                else:
                    logging.info(f"End altitude {end_height_km:.1f} km above 40 km — skipping automatic dark flight.")
                    darkflight._clean_outputs(event_dir)
            except Exception as e:
                logging.error(f"Dark flight simulation failed: {e}", exc_info=True)

        # --- Infrasound fit (after wind profile if available) ---
        try:
            infra_files = list(event_dir.glob('*/cam*/infra.txt'))
            if len(infra_files) >= 3:
                _fetch_infra_wind_profiles(event_dir, date.timestamp())
                infra_out = event_dir / 'infra_fit.json'
                infra_report = event_dir / 'infra_fit_report.txt'
                cmd = [
                    sys.executable,
                    str(Config.BIN_DIR / 'infra_fit.py'),
                    str(event_dir),
                    '--output', str(infra_out),
                    '--report', str(infra_report),
                ]
                if verbose:
                    cmd.append('--verbose')
                if verbose:
                    env = os.environ.copy()
                    env.setdefault('OMP_NUM_THREADS', '1')
                    env.setdefault('OPENBLAS_NUM_THREADS', '1')
                    env.setdefault('MKL_NUM_THREADS', '1')
                    env.setdefault('NUMEXPR_NUM_THREADS', '1')
                    p = subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
                    try:
                        if p.stdout is not None:
                            for line in p.stdout:
                                try:
                                    print(line, end='')
                                except Exception:
                                    pass
                    finally:
                        rc = p.wait()
                    class _R:
                        pass
                    rr = _R()
                    rr.returncode = int(rc)
                    proc = rr
                else:
                    env = os.environ.copy()
                    env.setdefault('OMP_NUM_THREADS', '1')
                    env.setdefault('OPENBLAS_NUM_THREADS', '1')
                    env.setdefault('MKL_NUM_THREADS', '1')
                    env.setdefault('NUMEXPR_NUM_THREADS', '1')
                    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
                if proc.returncode != 0:
                    if verbose:
                        msg = (
                            "Infrasound fit failed. Continuing without infrasound source. "
                            f"returncode={proc.returncode}"
                        )
                    else:
                        stderr_snip = (proc.stderr or '').strip()[:400]
                        stdout_snip = (proc.stdout or '').strip()[:400]
                        msg = (
                            "Infrasound fit failed. Continuing without infrasound source. "
                            f"returncode={proc.returncode} "
                            f"stdout={stdout_snip} "
                            f"stderr={stderr_snip}"
                        )
                    logging.warning(msg)
                    if infra_report.exists():
                        logging.warning(f"Infrasound fit report: {infra_report}")
                elif infra_out.exists():
                    try:
                        analysis_results['infra_fit'] = json.loads(infra_out.read_text(encoding='utf-8'))
                        if analysis_results['infra_fit'].get('summary'):
                            logging.info(f"Infrasound fit: {analysis_results['infra_fit'].get('summary')}")
                        if infra_report.exists():
                            logging.info(f"Infrasound fit report: {infra_report}")
                    except Exception as e:
                        logging.warning(f"Could not read {infra_out}: {e}")

                    # Re-generate KML so it can include the infrasound source placemark.
                    try:
                        fb2kml(str(res_filename))
                    except Exception as e:
                        logging.warning(f"Failed to regenerate KML after infrasound fit: {e}")

                    # Re-generate maps so marker is present even if outputs were already generated.
                    try:
                        for lang in SUPPORTED_LANGS:
                            translations = load_translations(lang)
                            file_prefix = '' if lang == DEFAULT_LANG else f'{lang}_'

                            plot_opts = {
                                'doplot': 'save',
                                'interactive': True,
                                'autoborders': True,
                                'azonly': False,
                                'mapres': 'i',
                            }
                            try:
                                infra_fit = analysis_results.get('infra_fit')
                                if infra_fit and 'lat' in infra_fit and 'lon' in infra_fit:
                                    elev_km = float(infra_fit.get('elev_m', 0.0)) / 1000.0
                                    if 5.0 <= elev_km <= 80.0:
                                        extra_markers = []

                                        extra_markers.append({
                                            'kind': 'infra_source',
                                            'lat': float(infra_fit['lat']),
                                            'lon': float(infra_fit['lon']),
                                            'elev_m': float(infra_fit.get('elev_m', 0.0)),
                                            'label': (lambda _t0: (translations.get('infrasound_source', 'Infrasound source') + (f" {_t0}" if _t0 else "")))(
                                                (datetime.datetime.fromtimestamp(float(infra_fit.get('t0_unix')), tz=datetime.timezone.utc).strftime('%H:%M:%S')
                                                 if infra_fit.get('t0_unix') is not None else "")
                                            ),
                                            'color': '#006400',
                                            'label_color': 'black',
                                            'symbol': 'o',
                                            'plotly_symbol': 'circle',
                                            'size': 7,
                                            'drop_to_ground': True,
                                        })

                                        infra_sites = infra_fit.get('stations_all') or infra_fit.get('stations') or []
                                        for st in infra_sites:
                                            try:
                                                st_code = str(st.get('code', '')).strip()
                                                st_name = str(st.get('station', '')).strip()
                                                st_label = st_code or st_name
                                                is_inlier = bool(st.get('is_inlier', True))
                                                extra_markers.append({
                                                    'kind': 'infra_detection',
                                                    'lat': float(st.get('lat')),
                                                    'lon': float(st.get('lon')),
                                                    'elev_m': 0.0,
                                                    'label': st_label,
                                                    'color': '#006400' if is_inlier else '#777777',
                                                    'label_color': '#006400' if is_inlier else '#777777',
                                                    'symbol': '^' if is_inlier else 'o',
                                                    'plotly_symbol': 'triangle-up' if is_inlier else 'circle',
                                                    'size': 5 if is_inlier else 4,
                                                    'drop_to_ground': False,
                                                    'opacity': 0.9 if is_inlier else 0.55,
                                                })
                                            except Exception:
                                                continue

                                        plot_opts['extra_markers'] = extra_markers

                                        paths = []
                                        for ring in (infra_fit.get('isochrones') or []):
                                            try:
                                                paths.append({
                                                    'label': f"Isochrone {ring.get('code','')}",
                                                    'color': '#006400',
                                                    'lats': ring.get('lats'),
                                                    'lons': ring.get('lons'),
                                                    'elev_km': float(ring.get('alt_km', elev_km)),
                                                    'station_lat': ring.get('station_lat'),
                                                    'station_lon': ring.get('station_lon'),
                                                    'station_elev_m': ring.get('station_elev_m'),
                                                })
                                            except Exception:
                                                continue
                                        if paths:
                                            plot_opts['extra_paths'] = paths
                            except Exception:
                                pass

                            generate_metrack_plots(
                                analysis_results['metrack_info'],
                                analysis_results['metrack_plot_data'],
                                plot_opts,
                                translations=translations,
                                output_prefix=file_prefix,
                            )

                            svg_path = event_dir / f"{file_prefix}map.svg"
                            if svg_path.exists():
                                svg_to_jpg(svg_path, svg_path.with_suffix('.jpg'), Config.SVG_MAP_DPI)
                    except Exception as e:
                        logging.warning(f"Failed to regenerate maps after infrasound fit: {e}")
            else:
                logging.info("No/insufficient infra.txt files found (need >=3). Skipping infrasound fit.")
        except Exception as e:
            logging.warning(f"Infrasound fit step failed. Continuing: {e}", exc_info=True)

    _export_event_json(event_dir)

    if is_multistation and analysis_results:
        event_time_utc = date.replace(tzinfo=pytz.utc)
        current_time_utc = datetime.datetime.now(pytz.utc)
        event_age = current_time_utc - event_time_utc
        max_age_seconds = Config.MAX_EVENT_AGE_FOR_TWEET_HOURS * 3600

        if event_age.total_seconds() > max_age_seconds:
            logging.info(f"Event is older than {Config.MAX_EVENT_AGE_FOR_TWEET_HOURS} hours ({event_age}). Skipping tweet.")
        else:
            resdat = analysis_results['resdat']
            height_valid = 10 < resdat.height[0] <= 150 and 10 <= resdat.height[1] <= 150
            
            # For tweeting, we use the 'nb' name. If raw name is 'nb', we use that.
            # If raw name is code, we translate.
            raw_shower_name = analysis_results['orbit_data'].get('showername', '')
            showername_sg = raw_shower_name
            
            # Optional: Ensure tweet uses 'nb' explicitly if raw wasn't nb
            if raw_shower_name and raw_shower_name in nb_translations.get('showers', {}):
                 showername_sg = nb_translations['showers'][raw_shower_name]

            send_tweet(event_dir, date, analysis_results['placename'], 
                       showername_sg, 
                       len(station_codes), analysis_results['first_run'], height_valid, nb_translations)

    elif not is_multistation:
        logging.info("Not enough stations for triangulation. Skipping tweet.")
        
    os.chdir(original_cwd)
    logging.info(f"Returned to original directory: {original_cwd}")


def main():
    """Main script execution flow."""

    # Very early debug logging - write to /tmp before any setup
    try:
        with open('/tmp/fetch_py_start.log', 'a') as _f:
            _f.write(f"fetch.py main() started at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            _f.write(f"  sys.argv: {sys.argv}\n")
            _f.write(f"  __file__: {__file__}\n")
            _f.write(f"  os.getcwd(): {os.getcwd()}\n")
            _f.write(f"  getuid: {os.getuid()}\n")
    except OSError:
        pass  # log file may be owned by another user in sticky /tmp

    # --- Register cleanup to fix terminal echo on exit ---
    atexit.register(restore_terminal_state)
    
    parser = argparse.ArgumentParser(
        description="Fetch and process meteor data, or reprocess an existing event directory.",
        usage="""
    To fetch:     python3 fetch.py <station> <port> <remote_dir> [--nosplit]
    To reprocess: python3 fetch.py <local_event_directory> [--fast] [--all] [--origcen] [--force-plots] [--min-speed SPEED] [--nosplit]
    Dark flight:  python3 fetch.py <local_event_directory> --darkflight-only [--darkflight-args <darkflight.py options...>]
        """
    )
    if hasattr(parser, 'color'):
        parser.color = False
    parser.add_argument("arg1", help="Station name OR path to local event directory for reprocessing.")
    parser.add_argument("port", nargs='?', help="SSH port (if fetching).")
    parser.add_argument("remote_dir", nargs='?', help="Remote directory path (if fetching).")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="For reprocessing mode: skips slow video processing (process.py) "
             "and wind data fetching, and only regenerates analysis, plots, and tables."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Skip elimination of outlier stations (disables RANSAC)."
    )
    parser.add_argument(
        "--nosplit",
        action="store_true",
        help="Disable spatial and timing outlier splitting; keep all observations in the parent event (implies --all)."
    )
    parser.add_argument(
        "--origcen",
        action="store_true",
        help="Use original centroid.txt data instead of calculated centroid2.txt."
    )
    parser.add_argument(
        "--force-plots",
        action="store_true",
        help="Deprecated compatibility option; trajectory, speed, and triangulation "
             "reports are generated whenever a valid atmospheric fit exists."
    )
    parser.add_argument(
        "--min-speed",
        type=float,
        default=None,
        help="Override the minimum physically plausible speed (km/s). "
             "If omitted, it is derived from the fitted altitude as circular-orbit speed minus 1 km/s."
    )
    parser.add_argument(
        "--no-refraction",
        action="store_true",
        help="Disable atmospheric delta-z refraction correction in "
             "trajectory and speed-profile fitting."
    )
    parser.add_argument(
        "--darkflight-args",
        nargs=argparse.REMAINDER,
        metavar="OPTION",
        help="Pass all remaining arguments to darkflight.py (put this last), "
             "e.g. --darkflight-args --mag -18 --mc 100 --density 2500,7000."
    )
    parser.add_argument(
        "--density",
        type=str,
        default=None,
        help="Reference meteoroid density in kg/m3 for dark-flight; accepts "
             "a comma-separated list for forward models. Prefer --darkflight-args --density VALUE."
    )
    parser.add_argument(
        "--darkflight-only",
        action="store_true",
        help="Run only darkflight for an existing event using saved .res/speed-fit inputs; "
             "skip fetching, trajectory processing, wind downloads and unrelated reports."
    )
    parser.add_argument(
        "--infrasound",
        action="store_true",
        help="For reprocessing mode: skip pre-processing and only run infrasound fitting (infra_fit.py) for the event."
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output (passes --verbose to infra_fit.py and prints progress)."
    )
    
    args = parser.parse_args()

    is_reprocessing = args.port is None and args.remote_dir is None
    if args.darkflight_only and not is_reprocessing:
        parser.error('--darkflight-only requires an existing local event directory, not a remote fetch')
    if args.darkflight_only and (args.infrasound or args.all or args.origcen or args.force_plots
                                or args.min_speed is not None or args.nosplit or args.no_refraction):
        parser.error('--darkflight-only cannot be combined with trajectory or infrasound processing options')
    darkflight_options = None
    if args.darkflight_args is not None or args.density is not None or args.darkflight_only:
        if not DARKFLIGHT_AVAILABLE:
            parser.error('darkflight.py is unavailable')
        forwarded = ['--density', str(args.density)] if args.density is not None else []
        darkflight_options = darkflight.parse_args(
            [args.arg1, *forwarded, *(args.darkflight_args or [])],
            default_mc=0 if args.fast and is_reprocessing else 300)
    if args.darkflight_only:
        event_dir = Path(args.arg1).resolve()
        if not event_dir.is_dir():
            parser.error(f'Directory not found: {event_dir}')
        setup_logging(event_dir / 'darkflight_only.log')
        try:
            _run_darkflight_only(event_dir, darkflight_options)
        except Exception as e:
            logging.error(f'Dark-flight-only simulation failed: {e}', exc_info=True)
            sys.exit(1)
        return

    if is_reprocessing:
        # --- Reprocessing Mode ---
        final_event_dir = Path(args.arg1).resolve()
        if not final_event_dir.is_dir():
            sys.exit(f"Error: Directory not found: {final_event_dir}")
        
        log_name = 'reprocess_fast.log' if args.fast else 'reprocess.log'
        log_path = final_event_dir / log_name
        setup_logging(log_path)
        logging.info(f"--- Starting REPROCESSING{' (FAST MODE)' if args.fast else ''} for event directory: {final_event_dir} ---")
        
        try:
            date_str = final_event_dir.parent.name
            # Split event directories have a suffix (e.g. 231816_2); use the
            # leading 6-digit time for parsing.
            time_str = final_event_dir.name[:6]
            processing_date = datetime.datetime.strptime(date_str + time_str, '%Y%m%d%H%M%S')
        except (ValueError, IndexError):
            logging.error(f"Could not deduce date from path '{final_event_dir}'. Path must end in '<YYYYMMDD>/<HHMMSS>'.")
            sys.exit(f"Could not deduce date from path '{final_event_dir}'. Path must end in '<YYYYMMDD>/<HHMMSS>'.")
        
        try:
            p = final_event_dir / 'index.php'
            if p.exists() and not p.is_symlink():
                p.unlink()
            if not p.exists():
                p.symlink_to('../../report.php')
        except OSError as e:
            logging.warning(f"Could not create index.php symlink: {e}")
        
        try:
            process_event(final_event_dir, processing_date, fast=args.fast, all_stations=args.all,
                      use_orig_cen=args.origcen, infrasound_only=args.infrasound,
                      verbose=args.verbose, force_plots=args.force_plots, min_speed=args.min_speed,
                      nosplit=args.nosplit, darkflight_options=darkflight_options,
                      refraction=not args.no_refraction)
        except Exception as e:
            logging.critical(f"A critical error occurred during reprocessing: {e}", exc_info=True)
        finally:
            logging.info("--- Reprocessing script finished. ---")
        sys.exit(0)
        # --- End Reprocessing Mode ---


    # --- Fetch Mode ---
    if args.port is None or args.remote_dir is None:
         parser.error("Missing arguments. Both port and remote_dir are required for fetching.")
    
    if args.fast:
        logging.warning("--fast option is only supported for reprocessing mode. Ignoring.")
    
    if args.origcen:
        logging.warning("--origcen option is only relevant for reprocessing mode logic, but will be passed along.")

    station = re.sub(r'\W', '', args.arg1)
    port = re.sub(r'\D', '', args.port)
    remote_cleaned = re.sub(r'[^a-zA-Z0-9_/\-]', '', args.remote_dir)
    
    try:
        dir_parts = [p for p in remote_cleaned.split('/') if p]
        date_str, time_str, cam_name = dir_parts[3], dir_parts[4], dir_parts[1]
    except IndexError:
        logging.error(f"Could not parse remote directory structure: {remote_cleaned}")
        sys.exit(f"Could not parse remote directory structure: {remote_cleaned}")
        
    local_dir = Config.METEOR_DATA_DIR / date_str / time_str / station / cam_name
    
    log_path = local_dir.parent / 'fetch.log'
    setup_logging(log_path)
    logging.info(f"--- Starting FETCH for station {station}, remote dir {args.remote_dir} ---")

    if not fetch_data(station, port, remote_cleaned, local_dir):
        logging.error("Failed to fetch data. Exiting.")
        sys.exit("Failed to fetch data.")
        
    try:
        set_permissions(Config.METEOR_DATA_DIR / date_str)
    except Exception as e:
        logging.warning(f"Failed to set permissions on {Config.METEOR_DATA_DIR / date_str}: {e}")
        
    date_obj = datetime.datetime.strptime(date_str + time_str, '%Y%m%d%H%M%S')
    
    create_centroid_file(local_dir)
    final_event_dir = find_and_merge_event_directory(date_obj, station, local_dir)
    
    log_path = final_event_dir / 'process.log'
    setup_logging(log_path)
    logging.info(f"--- Event merged into {final_event_dir}. Starting main processing. ---")
    Config.log_paths()  # Debug: log which paths are being used

    proc_date_str = final_event_dir.parent.name
    proc_time_str = final_event_dir.name
    processing_date = datetime.datetime.strptime(proc_date_str + proc_time_str, '%Y%m%d%H%M%S')

    process_event_with_lock(final_event_dir, processing_date,
                            all_stations=args.all, use_orig_cen=args.origcen,
                            infrasound_only=args.infrasound, verbose=args.verbose,
                            nosplit=args.nosplit, darkflight_options=darkflight_options,
                            refraction=not args.no_refraction)
    logging.info("--- Script finished. ---")


def process_event_with_lock(event_dir: Path, processing_date: datetime.datetime,
                            all_stations: bool = False, use_orig_cen: bool = False,
                            infrasound_only: bool = False, verbose: bool = False,
                            nosplit: bool = False, darkflight_options=None,
                            refraction: bool = True):
    # Acquire an exclusive lock on the event directory so that concurrent
    # fetch.py instances (for different stations of the same event) do not
    # run process_event() simultaneously.  The second instance will block
    # here until the first finishes, then re-process with all station data.
    lock_path = event_dir / '.process_event.lock'
    lock_fd = None
    try:
        lock_fd = lock_path.open('w')
        logging.info(f"Acquiring exclusive lock on {lock_path} ...")
        # Try to acquire lock with 20-minute timeout, then steal if stale
        lock_acquired = False
        stole_lock = False
        for attempt in range(1200):  # 1200 attempts * 1 second = 20 minutes
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                lock_acquired = True
                break
            except IOError as e:
                if e.errno != errno.EAGAIN and e.errno != errno.EACCES:
                    raise
                time.sleep(1)
        if not lock_acquired:
            # Steal the lock - assume it's stale after 20 minutes
            logging.warning(f"Lock held for 20+ minutes, assuming stale. Stealing lock on {lock_path}")
            try:
                lock_fd.close()
                lock_path.unlink(missing_ok=True)
                lock_fd = lock_path.open('w')
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                lock_acquired = True
                stole_lock = True
                logging.info("Lock stolen successfully.")
            except Exception as e:
                logging.error(f"Failed to steal lock: {e}")
                sys.exit("Lock acquisition failed.")
        if stole_lock:
            logging.info("Starting process_event() with stolen lock.")
        else:
            logging.info("Lock acquired. Starting process_event().")

        process_event(event_dir, processing_date, fast=False, all_stations=all_stations, use_orig_cen=use_orig_cen, infrasound_only=infrasound_only, verbose=verbose, nosplit=nosplit, darkflight_options=darkflight_options, refraction=refraction)
    except Exception as e:
        logging.critical(f"A critical error occurred during event processing: {e}", exc_info=True)
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                lock_fd.close()
            except Exception:
                pass


if __name__ == '__main__':
    fetch_foreign_script = Path(__file__).parent / 'fetch_foreign.sh'
    try:
        argv = sys.argv[1:]
        legacy_remote_fetch_mode = (len(argv) == 3 and all((not str(a).startswith('-')) for a in argv))
    except Exception:
        legacy_remote_fetch_mode = False
    if legacy_remote_fetch_mode and fetch_foreign_script.exists():
        try:
            run_command([str(fetch_foreign_script)])
        except Exception as e:
            logging.warning(f"Failed to run fetch_foreign.sh: {e}")
    main()
