<?php
/**
 * On-demand month JSON provider for the Norwegian Meteor Network index table.
 * Serves cached month-YYYY-MM-<lang>.json when present and still consistent with
 * the nmn_*.json files in the event directories; otherwise regenerates it.
 */

define('BASE_PATH', __DIR__);

$month = $_GET['month'] ?? '';
$lang = $_GET['lang'] ?? 'nb';

$allowedLangs = ['nb', 'en', 'de', 'cs', 'fi', 'lv'];
if (!in_array($lang, $allowedLangs, true)) {
    $lang = 'nb';
}

if (!preg_match('/^(\d{4})-(0[1-9]|1[0-2])$/', $month, $m)) {
    http_response_code(400);
    header('Content-Type: application/json; charset=utf-8');
    echo json_encode(['error' => 'Invalid month parameter. Expected YYYY-MM.']);
    exit;
}

$year = (int)$m[1];
$monthNum = $m[2];

header('Content-Type: application/json; charset=utf-8');
header('Access-Control-Allow-Origin: *');

function monthEventDirs($year, $monthNum) {
    $monthDirPattern = BASE_PATH . sprintf('/%04d%s[0-9][0-9]/*', $year, $monthNum);
    return glob($monthDirPattern, GLOB_ONLYDIR) ?: [];
}

function canonicalEventJsonName($dateDir, $timeCode) {
    return 'nmn_' . $dateDir . '_' . substr($timeCode, 0, 6) . '.json';
}

function findEventJsonFile($date, $dateDir, $timeCode) {
    $canonical = canonicalEventJsonName($dateDir, $timeCode);
    if (is_file("{$date}/{$canonical}")) return $canonical;
    $hits = glob("{$date}/nmn_*.json") ?: [];
    if (empty($hits)) return '';
    sort($hits);
    return basename($hits[0]);
}

/**
 * Validate the part of a cached month file which can be invalidated by a
 * later event-JSON export.  Only entries which do not already name the
 * canonical nmn_YYYYMMDD_HHMMSS.json file need a filesystem check.
 */
function cachedMonthJsonIsFresh($cacheFile, $year, $monthNum) {
    $cachedEvents = json_decode((string)@file_get_contents($cacheFile), true);
    if (!is_array($cachedEvents)) return false;

    foreach ($cachedEvents as $ev) {
        if (!is_array($ev) || !isset($ev['d']) || !is_string($ev['d'])) return false;
        if (!preg_match('~^(\d{8})/(\d{6}(?:_\d+)?)$~', $ev['d'], $m)) continue;

        $cachedJson = (isset($ev['j']) && is_string($ev['j'])) ? $ev['j'] : '';
        $canonical = canonicalEventJsonName($m[1], $m[2]);
        if ($cachedJson === $canonical) continue;
        if (is_file(BASE_PATH . "/{$ev['d']}/{$canonical}")) return false;
    }
    return true;
}

function sendJson($json) {
    $etag = '"' . sha1($json) . '"';
    header('Cache-Control: no-cache');
    header('ETag: ' . $etag);
    $ifNoneMatch = trim((string)($_SERVER['HTTP_IF_NONE_MATCH'] ?? ''));
    if ($ifNoneMatch === '*' || ($ifNoneMatch !== '' && strpos($ifNoneMatch, $etag) !== false)) {
        http_response_code(304);
        exit;
    }
    echo $json;
    exit;
}

$cacheFile = BASE_PATH . "/month-{$year}-{$monthNum}-{$lang}.json";
if (is_file($cacheFile) && cachedMonthJsonIsFresh($cacheFile, $year, $monthNum)) {
    sendJson((string)file_get_contents($cacheFile));
}

$langPrefix = ($lang === 'nb') ? '' : ($lang . '_');

function formatDayWithSuffixLocal($day) {
    if (!in_array(($day % 100), [11, 12, 13], true)) {
        switch ($day % 10) {
            case 1: return $day . 'st';
            case 2: return $day . 'nd';
            case 3: return $day . 'rd';
        }
    }
    return $day . 'th';
}

$dates = monthEventDirs($year, $monthNum);
rsort($dates);

$events = [];
foreach ($dates as $date) {
    $dateDir = basename(dirname($date));
    $timeCode = basename($date);
    $dayOfMonth = (int)substr($dateDir, 6, 2);
    $formattedTime = substr_replace(substr_replace(substr($timeCode, 0, 6), ':', 4, 0), ':', 2, 0);
    if ($lang === 'en') {
        $formattedTimeForDisplay = formatDayWithSuffixLocal($dayOfMonth) . ' ' . $formattedTime;
    } else {
        $formattedTimeForDisplay = $dayOfMonth . '. ' . $formattedTime;
    }

    $isMultiStation = file_exists("{$date}/{$langPrefix}map.jpg") || file_exists("{$date}/map.jpg");
    $eventCode = $isMultiStation ? 'm' : 's';
    $showerType = 'none';

    if ($isMultiStation) {
        $tablesFile = "{$date}/{$langPrefix}tables.html";
        if (!file_exists($tablesFile)) $tablesFile = "{$date}/tables.html";
        if (file_exists($tablesFile)) {
            $tablesContent = @file_get_contents($tablesFile);
            if ($tablesContent !== false) {
                $endAltitude = null; $entrySpeed = null; $startAltitude = null;
                if (preg_match('/(Start height|Starthøgde|Anfangshöhe|Počáteční výška|Alkukorkeus|Sākuma augstums):<\/td><td>\s*([0-9,]+)\s*km/i', $tablesContent, $mm)) $startAltitude = (float)str_replace(',', '.', $mm[2]);
                if (preg_match('/(End height|Slutthøgde|Endhöhe|Konečná výška|Loppukorkeus|Beigu augstums):<\/td><td>\s*([0-9,]+)\s*km/i', $tablesContent, $mm)) $endAltitude = (float)str_replace(',', '.', $mm[2]);
                if (preg_match('/(Entry speed|Inngangshastighet|Eintrittsgeschwindigkeit|Vstupní rychlost|Tulonopeus|Ieejas ātrums):<\/td><td>\s*([0-9,]+)\s*km\/s/i', $tablesContent, $mm)) $entrySpeed = (float)str_replace(',', '.', $mm[2]);
                if ($startAltitude !== null && $endAltitude !== null && $entrySpeed !== null &&
                    $startAltitude > 40 && $startAltitude < 120 &&
                    $endAltitude > 10 && $endAltitude < 40 &&
                    $entrySpeed >= 10 && $entrySpeed <= 30) {
                    $eventCode = 'c';
                }
                if (stripos($tablesContent, 'Perseid') !== false) $showerType = 'perseider';
                elseif (stripos($tablesContent, 'taurid') !== false) {
                    if (stripos($tablesContent, 'Sørlige') !== false || stripos($tablesContent, 'Southern') !== false || stripos($tablesContent, 'Südliche') !== false || stripos($tablesContent, 'Jižní') !== false || stripos($tablesContent, 'Eteläiset') !== false || stripos($tablesContent, 'Dienvidu') !== false) $showerType = 'sorlige-taurider';
                    elseif (stripos($tablesContent, 'Nordlige') !== false || stripos($tablesContent, 'Northern') !== false || stripos($tablesContent, 'Nördliche') !== false || stripos($tablesContent, 'Severní') !== false || stripos($tablesContent, 'Pohjoiset') !== false || stripos($tablesContent, 'Ziemeļu') !== false) $showerType = 'nordlige-taurider';
                }
                elseif (stripos($tablesContent, 'Leonid') !== false) $showerType = 'leonider';
                elseif (stripos($tablesContent, 'Geminid') !== false) $showerType = 'geminider';
            }
        }
    }

    $locationInfo = '';
    if ($isMultiStation) {
        $locationFile = "{$date}/location.txt";
        if (file_exists($locationFile)) {
            $locationInfo = trim((string)@file_get_contents($locationFile));
        }
    } else {
        $stationName = ''; $camNumbers = [];
        $detectionPaths = glob("{$date}/*/*/fireball_orig.jpg") ?: [];
        if (empty($detectionPaths)) $detectionPaths = glob("{$date}/*/*/fireball.jpg") ?: [];
        foreach ($detectionPaths as $imgPath) {
            $parts = explode('/', substr($imgPath, strlen($date) + 1));
            if (count($parts) >= 2) {
                if (empty($stationName)) $stationName = $parts[0];
                $camNum = preg_replace('/[^0-9]/', '', $parts[1]);
                if (!empty($camNum) && !in_array($camNum, $camNumbers)) $camNumbers[] = $camNum;
            }
        }
        if (!empty($stationName)) {
            sort($camNumbers, SORT_NUMERIC);
            $locationInfo = '(' . $stationName . ' ' . implode(', ', $camNumbers) . ')';
        }
    }

    $cleanDate = ltrim($date, './');
    $prefixLen = strlen($date) + 1;

    $procList = [];
    foreach (glob("{$date}/*/*/fireball.jpg") ?: [] as $imgPath) {
        $camRel = dirname(substr($imgPath, $prefixLen));
        $hasVid = file_exists(substr($imgPath, 0, -4) . '.webm') ? 1 : 0;
        $procList[] = $hasVid ? [$camRel, 1] : [$camRel];
    }
    $unprocList = [];
    foreach (glob("{$date}/*/*/fireball_orig.jpg") ?: [] as $imgPath) {
        $camRel = dirname(substr($imgPath, $prefixLen));
        $hasVid = file_exists(substr($imgPath, 0, -9) . '_orig.webm') ? 1 : 0;
        $unprocList[] = $hasVid ? [$camRel, 1] : [$camRel];
    }

    $jsonFile = findEventJsonFile($date, $dateDir, $timeCode);

    $rec = [
        'd' => "{$dateDir}/{$timeCode}",
        't' => $formattedTimeForDisplay,
        'e' => $eventCode,
    ];
    if ($locationInfo !== '') $rec['l'] = $locationInfo;
    if ($showerType !== 'none') $rec['s'] = $showerType;
    if ($jsonFile !== '') $rec['j'] = $jsonFile;
    if (!empty($procList)) $rec['p'] = $procList;
    if (!empty($unprocList)) $rec['u'] = $unprocList;
    $events[] = $rec;
}

$json = json_encode($events, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);

// Cache completed past months, and refresh pre-generated cache files for the
// current month when they were present but stale.
$currentYm = gmdate('Y-m');
if ($month < $currentYm || is_file($cacheFile)) {
    $tmp = $cacheFile . '.' . getmypid() . '.tmp';
    if (@file_put_contents($tmp, $json) !== false) {
        @chmod($tmp, 0664);
        @rename($tmp, $cacheFile);
    }
}

sendJson($json);
