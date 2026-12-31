<?php
/**
 * json-tar.php — Streams a tar.bz2 archive of all nmn_*.json files in event
 * directories within a date range.
 *
 * Usage: json-tar.php?from=YYYY-MM-DD&to=YYYY-MM-DD
 *
 * Events live in YYYYMMDD/HHMMSS/ directories in the current working
 * directory; every matching nmn_*.json file is included with its
 * YYYYMMDD/HHMMSS/ path inside the archive. Output is bzip2-compressed.
 */

$from = isset($_GET['from']) ? trim($_GET['from']) : '';
$to = isset($_GET['to']) ? trim($_GET['to']) : '';

if (!preg_match('/^\d{4}-\d{2}-\d{2}$/', $from) || !preg_match('/^\d{4}-\d{2}-\d{2}$/', $to)) {
    http_response_code(400);
    header('Content-Type: text/plain; charset=utf-8');
    echo "Ugyldig datoformat. Bruk from=YYYY-MM-DD&to=YYYY-MM-DD\n";
    exit;
}

$fromDay = str_replace('-', '', $from);
$toDay = str_replace('-', '', $to);
if ($fromDay > $toDay) {
    $tmp = $fromDay; $fromDay = $toDay; $toDay = $tmp;
}

// Abuse protection: the UI caps at 150 days; allow a full year server-side.
if ((strtotime($to) - strtotime($from)) / 86400 > 366) {
    http_response_code(400);
    header('Content-Type: text/plain; charset=utf-8');
    echo "Tidsrommet kan ikke være lengre enn 366 dager.\n";
    exit;
}

// Collect all matching json files in one pass over the day directories.
$files = [];
$dayDirs = glob('2*', GLOB_ONLYDIR) ?: [];
foreach ($dayDirs as $dayDir) {
    if (!preg_match('/^\d{8}$/', $dayDir)) continue;
    if (strcmp($dayDir, $fromDay) < 0 || strcmp($dayDir, $toDay) > 0) continue;
    foreach (glob($dayDir . '/*/nmn_*.json') ?: [] as $path) {
        if (is_file($path)) $files[] = $path;
    }
}
sort($files);

if (!$files) {
    http_response_code(404);
    header('Content-Type: text/plain; charset=utf-8');
    echo "Ingen JSON-filer funnet i tidsrommet {$from} – {$to}.\n";
    exit;
}

set_time_limit(0);

// Stream the archive straight through `tar | bzip2` without ever writing
// the uncompressed tar to disk. Only a tiny temp file list is used.
$listFile = tempnam(sys_get_temp_dir(), 'nmn-list-');
if ($listFile === false) {
    http_response_code(500);
    exit;
}
file_put_contents($listFile, implode("\n", $files) . "\n");
register_shutdown_function(function () use ($listFile) {
    @unlink($listFile);
});

header('Content-Type: application/x-bzip2');
header('Content-Disposition: attachment; filename="nmn-json-' . $from . '_' . $to . '.tar.bz2"');
header('Cache-Control: no-store');
while (ob_get_level()) ob_end_clean();

$cmd = 'cd ' . escapeshellarg(__DIR__)
    . ' && tar --no-recursion --ignore-failed-read -cf - -T ' . escapeshellarg($listFile)
    . ' 2>/dev/null | bzip2 -c';
$bz = popen($cmd, 'rb');
if ($bz) {
    fpassthru($bz);
    pclose($bz);
}
@unlink($listFile);
