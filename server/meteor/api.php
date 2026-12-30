<?php
/**
 * Open read-only API for listing recent NMN meteor events and downloading
 * nmn_YYYYMMDD_HHMMSS.json / obs_*.txt data.
 *
 * Examples:
 *   /meteor/api.php                         -> JSON index for the last 7 UTC days
 *   /meteor/api.php?days=3&multistation=1   -> Last 3 days, multi-station only
 *   /meteor/api.php?date=20261227           -> Single UTC date
 *   /meteor/api.php?night=20261227          -> Observing night (12:00 UTC -> +24h)
 *   /meteor/api.php?from=20261201&to=20261227&multistation=1&format=zip
 *   /meteor/api.php?night=20261227&format=obs     -> Combined obs_*.txt lines
 *   /meteor/api.php?days=7&format=ndjson          -> Streamed nmn_*.json (1 per line)
 */

declare(strict_types=1);

date_default_timezone_set('UTC');

header('Access-Control-Allow-Origin: *');
header('Cache-Control: public, max-age=60');

function api_error(int $status, string $message): void {
    http_response_code($status);
    header('Content-Type: application/json; charset=utf-8');
    echo json_encode(['error' => $message], JSON_UNESCAPED_SLASHES) . "\n";
    exit;
}

function parse_ymd(?string $raw): ?DateTimeImmutable {
    if ($raw === null || $raw === '') {
        return null;
    }
    $clean = str_replace('-', '', trim($raw));
    if (!preg_match('/^\d{8}$/', $clean)) {
        return null;
    }
    $dt = DateTimeImmutable::createFromFormat('!Ymd', $clean, new DateTimeZone('UTC'));
    if ($dt === false || $dt->format('Ymd') !== $clean) {
        return null;
    }
    return $dt;
}

function find_event_json(string $eventDir, string $dateStr, string $timeStr): ?string {
    $cand = "{$eventDir}/nmn_{$dateStr}_{$timeStr}.json";
    if (is_file($cand)) {
        return basename($cand);
    }
    $hits = glob("{$eventDir}/nmn_*.json") ?: [];
    return !empty($hits) ? basename($hits[0]) : null;
}

function find_first_matching(string $eventDir, string $pattern): ?string {
    $hits = glob("{$eventDir}/{$pattern}") ?: [];
    if (empty($hits)) {
        return null;
    }
    sort($hits);
    return basename($hits[0]);
}

function base_meteor_url(): string {
    $scheme = (!empty($_SERVER['HTTPS']) && $_SERVER['HTTPS'] !== 'off') ? 'https' : 'http';
    if (!empty($_SERVER['HTTP_X_FORWARDED_PROTO'])) {
        $scheme = explode(',', $_SERVER['HTTP_X_FORWARDED_PROTO'])[0];
    }
    $host = $_SERVER['HTTP_HOST'] ?? 'norskmeteornettverk.no';
    return "{$scheme}://{$host}/meteor";
}

// --- Parse query parameters ---
$format = strtolower(trim((string)($_GET['format'] ?? 'json')));
if (!in_array($format, ['json', 'obs', 'ndjson', 'zip'], true)) {
    api_error(400, "Invalid format '{$format}'. Allowed: json, obs, ndjson, zip.");
}

$multiOnly = in_array(
    strtolower(trim((string)($_GET['multistation'] ?? ''))),
    ['1', 'true', 'yes'],
    true
);

$isBulk = in_array($format, ['zip', 'ndjson'], true);
$maxRangeDays = $isBulk ? 31 : 366;
$maxLimit = $isBulk ? 500 : 2000;

$limit = $maxLimit;
if (isset($_GET['limit']) && $_GET['limit'] !== '') {
    if (!ctype_digit((string)$_GET['limit'])) {
        api_error(400, 'Invalid limit: expected positive integer.');
    }
    $limit = max(1, min($maxLimit, (int)$_GET['limit']));
}

$startTs = null;
$endTs = null;
$dateKeys = [];
$queryMeta = [
    'format' => $format,
    'multistation' => $multiOnly,
    'limit' => $limit,
];

$today = new DateTimeImmutable('today', new DateTimeZone('UTC'));

if (isset($_GET['night']) && $_GET['night'] !== '') {
    $nightDt = parse_ymd((string)$_GET['night']);
    if ($nightDt === null) {
        api_error(400, 'Invalid night parameter: expected YYYYMMDD or YYYY-MM-DD.');
    }
    $nextDt = $nightDt->modify('+1 day');
    $startTs = $nightDt->setTime(12, 0, 0)->getTimestamp();
    $endTs = $nextDt->setTime(12, 0, 0)->getTimestamp() - 1;
    $dateKeys = [$nightDt->format('Ymd'), $nextDt->format('Ymd')];
    $queryMeta['night'] = $nightDt->format('Y-m-d');
    $label = 'night_' . $nightDt->format('Ymd');
} elseif (isset($_GET['date']) && $_GET['date'] !== '') {
    $d = parse_ymd((string)$_GET['date']);
    if ($d === null) {
        api_error(400, 'Invalid date parameter: expected YYYYMMDD or YYYY-MM-DD.');
    }
    $dateKeys = [$d->format('Ymd')];
    $queryMeta['date'] = $d->format('Y-m-d');
    $label = $d->format('Ymd');
} elseif ((isset($_GET['from']) && $_GET['from'] !== '') || (isset($_GET['to']) && $_GET['to'] !== '')) {
    $fromDt = parse_ymd((string)($_GET['from'] ?? ''));
    $toDt = parse_ymd((string)($_GET['to'] ?? '')) ?? $today;
    if ($fromDt === null) {
        api_error(400, 'Invalid from parameter: expected YYYYMMDD or YYYY-MM-DD.');
    }
    if ($toDt < $fromDt) {
        api_error(400, 'Parameter to must be on or after from.');
    }
    $spanDays = (int)$fromDt->diff($toDt)->days + 1;
    if ($spanDays > $maxRangeDays) {
        api_error(400, "Date range too large ({$spanDays} days; max {$maxRangeDays} for format={$format}).");
    }
    for ($cur = $fromDt; $cur <= $toDt; $cur = $cur->modify('+1 day')) {
        $dateKeys[] = $cur->format('Ymd');
    }
    $queryMeta['from'] = $fromDt->format('Y-m-d');
    $queryMeta['to'] = $toDt->format('Y-m-d');
    $label = $fromDt->format('Ymd') . '_' . $toDt->format('Ymd');
} else {
    $days = 7;
    if (isset($_GET['days']) && $_GET['days'] !== '') {
        if (!ctype_digit((string)$_GET['days'])) {
            api_error(400, 'Invalid days parameter: expected integer.');
        }
        $days = (int)$_GET['days'];
    }
    if ($days < 1 || $days > $maxRangeDays) {
        api_error(400, "Parameter days must be between 1 and {$maxRangeDays} for format={$format}.");
    }
    $fromDt = $today->modify('-' . ($days - 1) . ' days');
    for ($cur = $fromDt; $cur <= $today; $cur = $cur->modify('+1 day')) {
        $dateKeys[] = $cur->format('Ymd');
    }
    $queryMeta['days'] = $days;
    $label = "last_{$days}d";
}

// --- Discover matching event directories (newest first) ---
$baseDir = __DIR__;
rsort($dateKeys, SORT_STRING);

$events = [];
foreach ($dateKeys as $dateStr) {
    $datePath = "{$baseDir}/{$dateStr}";
    if (!is_dir($datePath)) {
        continue;
    }
    $entries = @scandir($datePath);
    if ($entries === false) {
        continue;
    }
    rsort($entries, SORT_STRING);
    foreach ($entries as $timeStr) {
        if (!preg_match('/^\d{6}(_\d+)?$/', $timeStr)) {
            continue;
        }
        $evPath = "{$datePath}/{$timeStr}";
        if (!is_dir($evPath)) {
            continue;
        }
        $hms = substr($timeStr, 0, 6);
        $evDt = DateTimeImmutable::createFromFormat('!YmdHis', $dateStr . $hms, new DateTimeZone('UTC'));
        if ($evDt === false) {
            continue;
        }
        $evTs = $evDt->getTimestamp();
        if ($startTs !== null && ($evTs < $startTs || $evTs > $endTs)) {
            continue;
        }

        $resFile = find_first_matching($evPath, 'obs_*.res');
        $obsFile = find_first_matching($evPath, 'obs_*.txt');
        $kmlFile = find_first_matching($evPath, 'obs_*.kml');
        $jsonFile = find_event_json($evPath, $dateStr, $timeStr);

        $isMulti = ($resFile !== null) || is_file("{$evPath}/map.jpg") || !empty(glob("{$evPath}/*_map.jpg"));
        if ($multiOnly && !$isMulti) {
            continue;
        }
        if ($format === 'obs' && $obsFile === null) {
            continue;
        }
        if ($isBulk && $jsonFile === null) {
            continue;
        }

        $events[] = [
            'id' => "{$dateStr}/{$timeStr}",
            'date_str' => $dateStr,
            'time_str' => $timeStr,
            'date_utc' => $evDt->format('Y-m-d'),
            'time_utc' => $evDt->format('H:i:s'),
            'path' => $evPath,
            'multistation' => $isMulti,
            'json_file' => $jsonFile,
            'obs_file' => $obsFile,
            'res_file' => $resFile,
            'kml_file' => $kmlFile,
        ];

        if (count($events) >= $limit) {
            break 2;
        }
    }
}

// --- Format: obs (combined one-line station observations) ---
if ($format === 'obs') {
    header('Content-Type: text/plain; charset=utf-8');
    header("Content-Disposition: inline; filename=\"nmn_obs_{$label}.txt\"");
    foreach ($events as $ev) {
        if ($ev['obs_file'] === null) {
            continue;
        }
        $raw = @file_get_contents("{$ev['path']}/{$ev['obs_file']}");
        if ($raw === false || trim($raw) === '') {
            continue;
        }
        echo "# event {$ev['id']} ({$ev['date_utc']} {$ev['time_utc']} UTC)\n";
        echo rtrim($raw) . "\n";
    }
    exit;
}

// --- Format: ndjson (streamed full event JSONs, one per line) ---
if ($format === 'ndjson') {
    header('Content-Type: application/x-ndjson; charset=utf-8');
    header("Content-Disposition: inline; filename=\"nmn_events_{$label}.ndjson\"");
    foreach ($events as $ev) {
        if ($ev['json_file'] === null) {
            continue;
        }
        $raw = @file_get_contents("{$ev['path']}/{$ev['json_file']}");
        if ($raw === false) {
            continue;
        }
        $decoded = json_decode($raw, true);
        if (!is_array($decoded)) {
            continue;
        }
        echo json_encode($decoded, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE) . "\n";
    }
    exit;
}

// --- Format: zip (bundle of nmn_*.json files) ---
if ($format === 'zip') {
    if (!class_exists('ZipArchive')) {
        api_error(501, 'ZIP archive support (php-zip) is not available on this server; use format=ndjson instead.');
    }
    $tmpZip = tempnam(sys_get_temp_dir(), 'nmn_zip_');
    if ($tmpZip === false) {
        api_error(500, 'Could not allocate temporary file.');
    }
    $zip = new ZipArchive();
    if ($zip->open($tmpZip, ZipArchive::OVERWRITE) !== true) {
        @unlink($tmpZip);
        api_error(500, 'Could not create ZIP archive.');
    }
    $added = 0;
    foreach ($events as $ev) {
        if ($ev['json_file'] === null) {
            continue;
        }
        $fullPath = "{$ev['path']}/{$ev['json_file']}";
        if (is_file($fullPath)) {
            $zipName = "nmn_{$ev['date_str']}_{$ev['time_str']}.json";
            $zip->addFile($fullPath, $zipName);
            $added++;
        }
    }
    $zip->close();
    if ($added === 0) {
        @unlink($tmpZip);
        api_error(404, 'No exported JSON files matched the query.');
    }
    header('Content-Type: application/zip');
    header("Content-Disposition: attachment; filename=\"nmn_events_{$label}.zip\"");
    header('Content-Length: ' . filesize($tmpZip));
    readfile($tmpZip);
    @unlink($tmpZip);
    exit;
}

// --- Format: json (summary index with direct links) ---
$baseUrl = base_meteor_url();
$outEvents = [];
foreach ($events as $ev) {
    $evUrl = "{$baseUrl}/{$ev['id']}";
    $location = null;
    $locPath = "{$ev['path']}/location.txt";
    if (is_file($locPath)) {
        $locText = trim((string)@file_get_contents($locPath));
        if ($locText !== '') {
            $location = $locText;
        }
    }

    $stationCodes = [];
    $trajSummary = null;
    if ($ev['json_file'] !== null) {
        $jraw = @file_get_contents("{$ev['path']}/{$ev['json_file']}");
        $jdoc = ($jraw !== false) ? json_decode($jraw, true) : null;
        if (is_array($jdoc)) {
            if ($location === null && !empty($jdoc['event']['location'])) {
                $location = $jdoc['event']['location'];
            }
            if (!empty($jdoc['stations']) && is_array($jdoc['stations'])) {
                foreach ($jdoc['stations'] as $st) {
                    if (!empty($st['code']) && !in_array($st['code'], $stationCodes, true)) {
                        $stationCodes[] = $st['code'];
                    }
                }
            }
            if (!empty($jdoc['trajectory']) && is_array($jdoc['trajectory'])) {
                $tr = $jdoc['trajectory'];
                $kin = is_array($jdoc['kinematics'] ?? null) ? $jdoc['kinematics'] : [];
                $rad = is_array($tr['radiant'] ?? null) ? $tr['radiant'] : [];
                $trajSummary = [
                    'start_height_km' => $tr['start']['altitude_km'] ?? null,
                    'end_height_km' => $tr['end']['altitude_km'] ?? null,
                    'initial_speed_km_s' => $kin['initial_speed_km_s'] ?? null,
                    'mean_airspeed_km_s' => $tr['mean_airspeed_km_s'] ?? null,
                    'radiant_ra_deg' => $rad['ra_deg'] ?? null,
                    'radiant_dec_deg' => $rad['dec_deg'] ?? null,
                    'shower' => $rad['shower'] ?? null,
                ];
            }
        }
    }

    $outEvents[] = [
        'id' => $ev['id'],
        'date_utc' => $ev['date_utc'],
        'time_utc' => $ev['time_utc'],
        'location' => $location,
        'multistation' => $ev['multistation'],
        'stations' => $stationCodes,
        'trajectory' => $trajSummary,
        'report_url' => "{$evUrl}/",
        'json_url' => $ev['json_file'] !== null ? "{$evUrl}/{$ev['json_file']}" : null,
        'obs_url' => $ev['obs_file'] !== null ? "{$evUrl}/{$ev['obs_file']}" : null,
        'res_url' => $ev['res_file'] !== null ? "{$evUrl}/{$ev['res_file']}" : null,
        'kml_url' => $ev['kml_file'] !== null ? "{$evUrl}/{$ev['kml_file']}" : null,
    ];
}

header('Content-Type: application/json; charset=utf-8');
echo json_encode([
    'generated_utc' => gmdate('Y-m-d\TH:i:s\Z'),
    'query' => $queryMeta,
    'count' => count($outEvents),
    'events' => $outEvents,
], JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE) . "\n";
