import json
import math
import pickle
from pathlib import Path

import numpy as np
import pytest

import export_event
import metrack


def _make_event_dir(tmp_path: Path, with_pickles: bool = True) -> Path:
    ev_dir = tmp_path / '20261125' / '201951'
    ev_dir.mkdir(parents=True)

    (ev_dir / 'location.txt').write_text('Telemark', encoding='utf-8')

    obs_txt = ev_dir / 'obs_2026-11-25_20:19:51.txt'
    obs_txt.write_text(
        '8.65580 59.85050 120.0 130.0 45.0 30.0 1 1.50 400 128 255 255 GAU 1795637991.00 1883.0\n'
        '10.75220 59.91390 240.0 250.0 40.0 25.0 1 1.40 400 128 255 255 OSL 1795637991.10 95.0\n',
        encoding='utf-8',
    )

    res_txt = ev_dir / 'obs_2026-11-25_20:19:51.res'
    res_txt.write_text(
        '9.5000 59.600000 9.5000 59.6000 90.0 Start\n'
        '9.8000 59.400000 9.8000 59.4000 40.0 End\n'
        '8.65580 59.85050 9.55000 59.57000 82.000 GAU 1.883\n'
        '10.75220 59.91390 9.75000 59.43000 48.000 OSL 0.095\n',
        encoding='utf-8',
    )

    # Station 1: full event.txt + centroid2.txt + light.txt + pto
    gau_dir = ev_dir / 'gaustatoppen' / 'cam1'
    gau_dir.mkdir(parents=True)
    (gau_dir / 'event.txt').write_text(
        '[station]\n'
        'name = Gaustatoppen\n'
        'code = GAU\n'
        '[astronomy]\n'
        'latitude = 59.8505\n'
        'longitude = 8.6558\n'
        'elevation = 1883\n'
        '[summary]\n'
        'startpos = 120.0 45.0\n'
        'endpos = 130.0 30.0\n'
        'duration = 1.00\n'
        '[trail]\n'
        'timestamps = 1795637991.000 1795637991.500 1795637992.000\n'
        'coordinates = 120.00,45.00 125.00,37.50 130.00,30.00\n'
        'positions = 100.5,200.5 150.5,250.5 200.5,300.5\n'
        'brightness = 50 120 80\n'
        'size = 5 10 7\n'
        'frame_brightness = 12.5 18.0 14.0\n',
        encoding='utf-8',
    )
    (gau_dir / 'centroid2.txt').write_text(
        '0 0.00 45.01 120.02 1.0 GAU 2026-11-25 20:19:51.00 UTC\n'
        '1 0.50 37.51 125.02 1.0 GAU 2026-11-25 20:19:51.50 UTC\n'
        '2 1.00 30.01 130.02 1.0 GAU 2026-11-25 20:19:52.00 UTC\n',
        encoding='utf-8',
    )
    (gau_dir / 'gnomonic_corr_grid.pto').write_text('# pto\n', encoding='utf-8')

    # Station 2: centroid.txt + metrack line only (no event.txt)
    osl_dir = ev_dir / 'oslo' / 'cam2'
    osl_dir.mkdir(parents=True)
    (osl_dir / 'centroid.txt').write_text(
        '0 0.00 40.00 240.00 1.0 OSL 2026-11-25 20:19:51.10 UTC\n'
        '1 0.50 32.50 245.00 1.0 OSL 2026-11-25 20:19:51.60 UTC\n',
        encoding='utf-8',
    )
    (osl_dir / 'oslo-20261125201951.txt').write_text(
        '10.75220 59.91390 240.0 250.0 40.0 25.0 1 1.40 400 128 255 255 OSL 1795637991.10 95.0\n',
        encoding='utf-8',
    )

    (ev_dir / 'infra_fit.json').write_text(
        json.dumps({'lat': 59.5, 'lon': 9.65, 'elev_m': 35000.0}),
        encoding='utf-8',
    )
    (ev_dir / 'darkflight.json').write_text(
        json.dumps({'status': 'ok', 'mass_kg': 0.5}),
        encoding='utf-8',
    )

    if with_pickles:
        info = metrack.MetrackInfo()
        info.ground_track = 28.4
        info.course = 142.5
        info.incidence = 55.2
        info.error = 0.35
        info.fit_quality = 0.98
        info.speed = 18.2
        info.inlier_stations = ['GAU', 'OSL']
        info.radiant_ra = 45.1
        info.radiant_dec = 22.3
        info.radiant_ecllong = 48.0
        info.radiant_ecllat = 5.0
        info.shower = 'SPO'
        metrack_plot_data = {
            'full_obs_data': {'names': ['GAU', 'OSL']},
            'inlier_indices': [0, 1],
            'spatial_residuals': np.array([0.15, 0.25]),
        }
        with (ev_dir / '_metrack_plot_data.pkl').open('wb') as f:
            pickle.dump((info, metrack_plot_data), f)

        params = np.array([20.0, -2.0, 0.5, 0.0])
        pcov = np.diag([0.25, 0.04, 0.01, 0.01])
        reltime = np.array([0.0, 0.5, 1.0])
        pos = np.array([0.0, 9.7, 18.8])
        fbspd_results = {
            'success': True,
            'n_ok': 3,
            'initial_speed': 20.0,
            'initial_speed_uncertainty': 0.5,
        }
        fbspd_plot_data = {
            'final_merged_data': {
                'reltime': reltime,
                'pos': pos,
                'sig': np.array([0.1, 0.1, 0.1]),
                'refraction_deg': np.array([0.02, 0.03, 0.04]),
            },
            'final_params': params,
            'pcov': pcov,
            'n_ok': 3,
            'sigma_level': 1.0,
            'station_id_array': np.array([0, 0, 1]),
            'refraction_enabled': True,
            'station_error_details': [
                {'name': 'GAU', 'source_name': 'GAU', 'mse': 0.02, 'n_points': 2},
                {'name': 'OSL', 'source_name': 'OSL', 'mse': 0.03, 'n_points': 1},
            ],
        }
        with (ev_dir / '_fbspd_plot_data.pkl').open('wb') as f:
            pickle.dump((fbspd_results, fbspd_plot_data), f)

    return ev_dir


def test_export_event_complete_directory(tmp_path):
    ev_dir = _make_event_dir(tmp_path, with_pickles=True)
    doc = export_event.export_event(
        ev_dir,
        license_text='Non-commercial academic use with attribution.',
        sample_dt=0.25,
    )

    # Strict JSON round-trip (rejects NaN/Infinity)
    encoded = json.dumps(doc, allow_nan=False)
    decoded = json.loads(encoded)

    assert decoded['schema_version'] == export_event.SCHEMA_VERSION
    assert decoded['event']['id'] == '20261125/201951'
    assert decoded['event']['date_utc'] == '2026-11-25'
    assert decoded['event']['time_utc'] == '20:19:51'
    assert decoded['event']['location'] == 'Telemark'
    assert decoded['conventions']['license'] == 'Non-commercial academic use with attribution.'

    assert len(decoded['stations']) == 2
    by_code = {s['code']: s for s in decoded['stations']}

    gau = by_code['GAU']
    assert gau['name'] == 'Gaustatoppen'
    assert gau['lat_deg'] == pytest.approx(59.8505)
    assert gau['elevation_m'] == pytest.approx(1883.0)
    assert gau['inlier'] is True
    assert gau['spatial_residual_km'] == pytest.approx(0.15)
    assert gau['n_observations'] == 3
    assert gau['observations'][0]['az_deg'] == pytest.approx(120.0)
    assert gau['observations'][0]['az_projected_deg'] == pytest.approx(120.02)
    assert gau['observations'][0]['pixel_x'] == pytest.approx(100.5)
    assert gau['observations'][1]['brightness'] == pytest.approx(120.0)
    assert 'gnomonic_corr_grid.pto' in gau['calibration']['pto_files']

    osl = by_code['OSL']
    assert osl['n_observations'] == 2
    assert osl['lat_deg'] == pytest.approx(59.9139)
    assert osl['observations'][0]['az_deg'] == pytest.approx(240.0)

    traj = decoded['trajectory']
    assert traj['start']['altitude_km'] == pytest.approx(90.0)
    assert traj['end']['altitude_km'] == pytest.approx(40.0)
    assert traj['length_km'] > 50.0
    assert traj['radiant']['ra_deg'] == pytest.approx(45.1)
    assert len(traj['station_crossings']) == 2

    kin = decoded['kinematics']
    assert kin['n_points'] == 3
    assert kin['initial_speed_km_s'] == pytest.approx(20.0)
    assert kin['initial_speed_uncertainty_km_s'] == pytest.approx(0.5)
    assert kin['param_std']['v0_km_s'] == pytest.approx(0.5)
    assert kin['points'][0]['speed_sigma_km_s'] == pytest.approx(0.5)
    assert kin['points'][0]['altitude_km'] == pytest.approx(90.0, abs=0.5)
    assert len(kin['sampled_track']) == 5
    assert kin['sampled_track'][-1]['t_rel_s'] == pytest.approx(1.0)

    assert decoded['infrasound']['elev_m'] == pytest.approx(35000.0)
    assert decoded['darkflight']['mass_kg'] == pytest.approx(0.5)


def test_export_event_without_pickles_and_station_filter(tmp_path):
    ev_dir = _make_event_dir(tmp_path, with_pickles=False)
    doc = export_event.export_event(ev_dir, station_filter=['GAU'])

    assert [s['code'] for s in doc['stations']] == ['GAU']
    assert doc['trajectory']['start']['altitude_km'] == pytest.approx(90.0)
    assert doc['kinematics'] is None


def test_cli_stdout_and_output_dir(tmp_path, capsys):
    ev_dir = _make_event_dir(tmp_path, with_pickles=True)

    rc = export_event.main([str(ev_dir), '-o', '-'])
    assert rc == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed['event']['id'] == '20261125/201951'

    out_dir = tmp_path / 'bundle'
    rc2 = export_event.main([str(ev_dir), '--output-dir', str(out_dir), '--compact'])
    assert rc2 == 0
    expected_file = out_dir / 'nmn_20261125_201951.json'
    assert expected_file.is_file()
    parsed2 = json.loads(expected_file.read_text(encoding='utf-8'))
    assert parsed2['event']['id'] == '20261125/201951'


def test_sanitize_nonfinite_values():
    raw = {'a': float('nan'), 'b': float('inf'), 'c': np.float64(-math.inf), 'd': np.int64(7)}
    cleaned = export_event._sanitize_json(raw)
    assert cleaned == {'a': None, 'b': None, 'c': None, 'd': 7}
    json.dumps(cleaned, allow_nan=False)
