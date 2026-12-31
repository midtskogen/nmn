<?php
/**
 * Main script to generate static, multilingual HTML pages for meteor observations.
 *
 * This script is intended to be run via cron. It generates a separate HTML file
 * for each supported language, containing the observation data for the last 6 months.
 *
 * It can also be run in a secondary mode from the CLI with a year argument
 * (e.g., `php index-static.php 2024`) to generate multilingual yearly archive files.
 */

// --- Configuration & Setup ---
define('BASE_PATH', '/home/httpd/norskmeteornettverk.no/meteor');
chdir(BASE_PATH);

$isCliMode = php_sapi_name() == 'cli';
// This is a cron/CLI generator: a web hit must never trigger a full
// directory rescan + file writes (also, with register_argc_argv on, a
// ?YYYY query string would populate $argv over HTTP).
if (!$isCliMode) {
    http_response_code(403);
    exit('Forbidden');
}
$isYearArgProvided = isset($argv[1]);

// --- Translations ---
$translations = [
    'nb_NO' => [
        'lang_short' => 'nb',
        'lang_name' => 'Norsk',
        'archive_title_for_year' => 'Observasjoner for %d',
        'archive_part1_title' => '(januar - juni)',
        'archive_part2_title' => '(juli - desember)',
        'archive_back_link_text' => 'Tilbake til de siste registreringene',
        'filter_events_header' => 'Filtrer hendelser',
        'filter_show_all' => 'Vis alle',
        'filter_multi_station' => 'Flerstasjonshendelser',
        'filter_candidates' => 'Meteorittkandidater',
        'filter_perseids' => 'Perseider',
        'filter_southern_taurids' => 'Sørlige taurider',
        'filter_northern_taurids' => 'Nordlige taurider',
        'filter_leonids' => 'Leonider',
        'filter_geminids' => 'Geminider',
        'display_options_header' => 'Visningsvalg',
        'display_no_images' => 'Ingen bilder',
        'display_unprocessed' => 'Vis uprosseserte bilder',
        'display_processed' => 'Vis prosseserte bilder',
        'last_6_months' => 'Siste 6 måneder',
        'hidden_singular' => 'skjult',
        'hidden_plural' => 'skjulte',
        'month_names' => ["01" => "Januar", "02" => "Februar", "03" => "Mars", "04" => "April", "05" => "Mai", "06" => "Juni", "07" => "Juli", "08" => "August", "09" => "September", "10" => "Oktober", "11" => "November", "12" => "Desember"],
        'theme_label' => 'Tema',
        'theme_classic' => 'Klassisk',
        'theme_night' => 'Nattehimmel',
    ],
    'en_GB' => [
        'lang_short' => 'en',
        'lang_name' => 'English',
        'archive_title_for_year' => 'Detections for %d',
        'archive_part1_title' => '(January - June)',
        'archive_part2_title' => '(July - December)',
        'archive_back_link_text' => 'Back to the latest detections',
        'filter_events_header' => 'Filter Events',
        'filter_show_all' => 'Show all',
        'filter_multi_station' => 'Multi-station events',
        'filter_candidates' => 'Meteorite candidates',
        'filter_perseids' => 'Perseids',
        'filter_southern_taurids' => 'Southern Taurids',
        'filter_northern_taurids' => 'Northern Taurids',
        'filter_leonids' => 'Leonids',
        'filter_geminids' => 'Geminids',
        'display_options_header' => 'Display Options',
        'display_no_images' => 'No images',
        'display_unprocessed' => 'Show unprocessed images',
        'display_processed' => 'Show processed images',
        'last_6_months' => 'Last 6 months',
        'hidden_singular' => 'hidden',
        'hidden_plural' => 'hidden',
        'month_names' => ["01" => "January", "02" => "February", "03" => "March", "04" => "April", "05" => "May", "06" => "June", "07" => "July", "08" => "August", "09" => "September", "10" => "October", "11" => "November", "12" => "December"],
        'theme_label' => 'Theme',
        'theme_classic' => 'Classic',
        'theme_night' => 'Night Sky',
    ],
    'de_DE' => [
        'lang_short' => 'de',
        'lang_name' => 'Deutsch',
        'archive_title_for_year' => 'Beobachtungen für %d',
        'archive_part1_title' => '(Januar - Juni)',
        'archive_part2_title' => '(Juli - Dezember)',
        'archive_back_link_text' => 'Zurück zu den neuesten Erfassungen',
        'filter_events_header' => 'Ereignisse filtern',
        'filter_show_all' => 'Alle anzeigen',
        'filter_multi_station' => 'Mehrstationsereignisse',
        'filter_candidates' => 'Meteoritenkandidaten',
        'filter_perseids' => 'Perseiden',
        'filter_southern_taurids' => 'Südliche Tauriden',
        'filter_northern_taurids' => 'Nördliche Tauriden',
        'filter_leonids' => 'Leoniden',
        'filter_geminids' => 'Geminiden',
        'display_options_header' => 'Anzeigeoptionen',
        'display_no_images' => 'Keine Bilder',
        'display_unprocessed' => 'Unverarbeitete Bilder anzeigen',
        'display_processed' => 'Verarbeitete Bilder anzeigen',
        'last_6_months' => 'Letzte 6 Monate',
        'hidden_singular' => 'versteckt',
        'hidden_plural' => 'versteckt',
        'month_names' => ["01" => "Januar", "02" => "Februar", "03" => "März", "04" => "April", "05" => "Mai", "06" => "Juni", "07" => "Juli", "08" => "August", "09" => "September", "10" => "Oktober", "11" => "November", "12" => "Dezember"],
        'theme_label' => 'Thema',
        'theme_classic' => 'Klassisch',
        'theme_night' => 'Nachthimmel',
    ],
    'cs_CZ' => [
        'lang_short' => 'cs',
        'lang_name' => 'Čeština',
        'archive_title_for_year' => 'Pozorování za rok %d',
        'archive_part1_title' => '(leden - červen)',
        'archive_part2_title' => '(červenec - prosinec)',
        'archive_back_link_text' => 'Zpět na nejnovější záznamy',
        'filter_events_header' => 'Filtrovat události',
        'filter_show_all' => 'Zobrazit vše',
        'filter_multi_station' => 'Vícestaniční události',
        'filter_candidates' => 'Kandidáti na meteority',
        'filter_perseids' => 'Perseidy',
        'filter_southern_taurids' => 'Jižní Tauridy',
        'filter_northern_taurids' => 'Severní Tauridy',
        'filter_leonids' => 'Leonidy',
        'filter_geminids' => 'Geminidy',
        'display_options_header' => 'Možnosti zobrazení',
        'display_no_images' => 'Žádné obrázky',
        'display_unprocessed' => 'Zobrazit nezpracované obrázky',
        'display_processed' => 'Zobrazit zpracované obrázky',
        'last_6_months' => 'Posledních 6 měsíců',
        'hidden_singular' => 'skrytý',
        'hidden_plural' => 'skryto',
        'month_names' => ["01" => "Leden", "02" => "Únor", "03" => "Březen", "04" => "Duben", "05" => "Květen", "06" => "Červen", "07" => "Červenec", "08" => "Srpen", "09" => "Září", "10" => "Říjen", "11" => "Listopad", "12" => "Prosinec"],
        'theme_label' => 'Motiv',
        'theme_classic' => 'Klasické',
        'theme_night' => 'Noční obloha',
    ],
    'fi_FI' => [
        'lang_short' => 'fi',
        'lang_name' => 'Suomi',
        'archive_title_for_year' => 'Havainnot vuodelta %d',
        'archive_part1_title' => '(tammi - kesäkuu)',
        'archive_part2_title' => '(heinä - joulukuu)',
        'archive_back_link_text' => 'Takaisin viimeisimpiin havaintoihin',
        'filter_events_header' => 'Suodata tapahtumia',
        'filter_show_all' => 'Näytä kaikki',
        'filter_multi_station' => 'Moniasemahavainnot',
        'filter_candidates' => 'Meteoriittiehdokkaat',
        'filter_perseids' => 'Perseidit',
        'filter_southern_taurids' => 'Eteläiset tauridit',
        'filter_northern_taurids' => 'Pohjoiset tauridit',
        'filter_leonids' => 'Leonidit',
        'filter_geminids' => 'Geminidit',
        'display_options_header' => 'Näyttöasetukset',
        'display_no_images' => 'Ei kuvia',
        'display_unprocessed' => 'Näytä käsittelemättömät kuvat',
        'display_processed' => 'Näytä käsitellyt kuvat',
        'last_6_months' => 'Viimeiset 6 kuukautta',
        'hidden_singular' => 'piilotettu',
        'hidden_plural' => 'piilotettua', // *** KORRIGERT HER ***
        'month_names' => ["01" => "Tammikuu", "02" => "Helmikuu", "03" => "Maaliskuu", "04" => "Huhtikuu", "05" => "Toukokuu", "06" => "Kesäkuu", "07" => "Heinäkuu", "08" => "Elokuu", "09" => "Syyskuu", "10" => "Lokakuu", "11" => "Marraskuu", "12" => "Joulukuu"],
        'theme_label' => 'Teema',
        'theme_classic' => 'Klassinen',
        'theme_night' => 'Yötaivas',
    ],
    'lv_LV' => [
        'lang_short' => 'lv',
        'lang_name' => 'Latviešu',
        'archive_title_for_year' => 'Novērojumi par %d. gadu',
        'archive_part1_title' => '(janvāris – jūnijs)',
        'archive_part2_title' => '(jūlijs – decembris)',
        'archive_back_link_text' => 'Atpakaļ uz jaunākajiem ierakstiem',
        'filter_events_header' => 'Filtrēt notikumus',
        'filter_show_all' => 'Rādīt visus',
        'filter_multi_station' => 'Vairāku staciju notikumi',
        'filter_candidates' => 'Meteorītu kandidāti',
        'filter_perseids' => 'Persejīdi',
        'filter_southern_taurids' => 'Dienvidu Taurīdi',
        'filter_northern_taurids' => 'Ziemeļu Taurīdi',
        'filter_leonids' => 'Leonīdi',
        'filter_geminids' => 'Geminīdi',
        'display_options_header' => 'Attēlošanas iestatījumi',
        'display_no_images' => 'Bez attēliem',
        'display_unprocessed' => 'Rādīt neapstrādātus attēlus',
        'display_processed' => 'Rādīt apstrādātus attēlus',
        'last_6_months' => 'Pēdējie 6 mēneši',
        'hidden_singular' => 'paslēpts',
        'hidden_plural' => 'paslēpti',
        'month_names' => ["01" => "Janvāris", "02" => "Februāris", "03" => "Marts", "04" => "Aprīlis", "05" => "Maijs", "06" => "Jūnijs", "07" => "Jūlijs", "08" => "Augusts", "09" => "Septembris", "10" => "Oktobris", "11" => "Novembris", "12" => "Decembris"],
        'theme_label' => 'Tēma',
        'theme_classic' => 'Klasiskā',
        'theme_night' => 'Nakts debess',
    ],
];

// --- Function Definitions ---

/**
 * Gathers and organizes event data from the filesystem for specific years.
 * @param array $yearsToScan An array of years to gather data for.
 * @return array A structured array of event paths, organized by year and month.
 */
function gatherEventData($yearsToScan) {
    $datesByYearMonth = [];
    foreach ($yearsToScan as $year) {
        $dateDirs = glob("./{$year}*", GLOB_ONLYDIR);
        if (!$dateDirs) continue;
        rsort($dateDirs);

        foreach ($dateDirs as $dateDir) {
            // Match 6-digit time dirs plus split-event siblings like 231816_2
            $timeDirs = array_values(preg_grep('~/\d{6}(_\d+)?$~', glob("{$dateDir}/*", GLOB_ONLYDIR) ?: []));
            foreach ($timeDirs as $timeDir) {
                if (!file_exists("{$timeDir}/index.php")) {
                    continue;
                }

                // Exclude pictureless observations (e.g. only obs_*.txt without generated images).
                // A valid event must have at least one expected media artifact.
                $hasFireballImages = !empty(glob("{$timeDir}/*/*/fireball*.jpg"));
                $hasMultiStationMedia = file_exists("{$timeDir}/map.jpg") || !empty(glob("{$timeDir}/*_map.jpg"));
                if (!$hasFireballImages && !$hasMultiStationMedia) {
                    continue;
                }

                $month = substr(basename($dateDir), 4, 2);
                $datesByYearMonth[$year][$month][] = $timeDir;
            }
        }
    }
    foreach ($datesByYearMonth as &$months) {
        if(is_array($months)){
            foreach ($months as &$events) {
                if(is_array($events)) rsort($events);
            }
        }
    }
    return $datesByYearMonth;
}

/**
 * Formats an English day of the month with the correct ordinal suffix (st, nd, rd, th).
 * @param int $day The day number.
 * @return string The formatted day string.
 */
function formatDayWithSuffix($day) {
    if (!in_array(($day % 100), [11, 12, 13])) {
        switch ($day % 10) {
            case 1: return $day . 'st';
            case 2: return $day . 'nd';
            case 3: return $day . 'rd';
        }
    }
    return $day . 'th';
}

/**
 * Writes a file atomically (temp file + rename) so concurrent web readers
 * never see a partially-written fragment.
 */
function atomic_write($path, $contents) {
    $tmp = $path . '.tmp.' . getmypid();
    if (file_put_contents($tmp, $contents) === false) return false;
    return rename($tmp, $path);
}

/**
 * Generates the HTML for a media item (image and potential video).
 * @param string $imgPath Path to the image file.
 * @param string $videoExt The video file extension to look for.
 * @param string $altText The alt text for the image.
 * @return string The generated HTML.
 */
function generateMediaItem($imgPath, $videoExt, $altText) {

    $basePath = str_replace(['_orig.jpg', '.jpg'], '', $imgPath);
    $videoFullPath = $basePath . $videoExt;
    $webVideoPath = '/meteor/' . $videoFullPath;
    $webImagePath = '/meteor/' . $imgPath;
    // Paths derive from (station-influenced) directory/file names — escape
    // them for the single-quoted HTML attribute context they land in.
    $webVideoPathEsc = htmlspecialchars($webVideoPath, ENT_QUOTES);
    $webImagePathEsc = htmlspecialchars($webImagePath, ENT_QUOTES);
    $altTextEsc = htmlspecialchars($altText, ENT_QUOTES);
    $videoDataAttr = file_exists($videoFullPath) ? "data-videosrc='{$webVideoPathEsc}'" : '';
    $placeholderSrc = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
    // Fixed 16:9 box (same trick as the station stats thumbnails): constant
    // size means no per-image getimagesize() I/O and no layout reflow while
    // lazy-loading. object-fit in CSS letterboxes odd aspect ratios.
    $imageHTML = "<img src='{$placeholderSrc}' data-src='{$webImagePathEsc}' width='256' height='72' loading='lazy' alt='{$altTextEsc}' {$videoDataAttr}>";
    return "<div class='media-swap-container'>{$imageHTML}</div>";
}

/**
 * Generates the HTML for the interactive filter controls.
 * @param array $t The translation array for the current language.
 * @return string The HTML for the filters.
 */
function generateFilterControls($t, $isArchivePage = false) {
    $dateLabels = [
        'nb' => ['header' => 'Tidsrom', 'from' => 'Fra', 'to' => 'Til', 'all' => 'Alle', 'download' => 'Last ned JSON (.tar.bz2)', 'download_title' => 'Last ned alle nmn_*.json-filer i valgt tidsrom som tar.bz2-arkiv'],
        'en' => ['header' => 'Time range', 'from' => 'From', 'to' => 'To', 'all' => 'All', 'download' => 'Download JSON (.tar.bz2)', 'download_title' => 'Download all nmn_*.json files in the selected time range as a tar.bz2 archive'],
        'de' => ['header' => 'Zeitraum', 'from' => 'Von', 'to' => 'Bis', 'all' => 'Alle', 'download' => 'JSON herunterladen (tar)', 'download_title' => 'Alle nmn_*.json-Dateien im gewählten Zeitraum als tar.bz2-Archiv herunterladen'],
        'cs' => ['header' => 'Časové období', 'from' => 'Od', 'to' => 'Do', 'all' => 'Vše', 'download' => 'Stáhnout JSON (.tar.bz2)', 'download_title' => 'Stáhnout všechny soubory nmn_*.json ve zvoleném období jako archiv tar.bz2'],
        'fi' => ['header' => 'Aikaväli', 'from' => 'Alkaen', 'to' => 'Asti', 'all' => 'Kaikki', 'download' => 'Lataa JSON (.tar.bz2)', 'download_title' => 'Lataa kaikki nmn_*.json-tiedostot valitulta aikaväliltä tar.bz2-arkistona'],
        'lv' => ['header' => 'Laika posms', 'from' => 'No', 'to' => 'Līdz', 'all' => 'Visi', 'download' => 'Lejupielādēt JSON (.tar.bz2)', 'download_title' => 'Lejupielādēt visus nmn_*.json failus izvēlētajā laika posmā kā tar.bz2 arhīvu'],
    ];
    $dl = $dateLabels[$t['lang_short']] ?? $dateLabels['en'];
    $defaultFrom = $isArchivePage ? '' : gmdate('Y-m-d', strtotime('-60 days'));
    $defaultTo = $isArchivePage ? '' : gmdate('Y-m-d');
    return <<<HTML
    <div class="filter-container">
        <fieldset>
            <legend>{$t['filter_events_header']}</legend>
            <label><input type="radio" name="eventFilter" value="all">{$t['filter_show_all']}</label>
            <label><input type="radio" name="eventFilter" value="multi-station" checked>{$t['filter_multi_station']}</label>
            <label><input type="radio" name="eventFilter" value="candidates">{$t['filter_candidates']}</label>
            <label><input type="radio" name="eventFilter" value="perseider">{$t['filter_perseids']}</label>
            <label><input type="radio" name="eventFilter" value="sorlige-taurider">{$t['filter_southern_taurids']}</label>
            <label><input type="radio" name="eventFilter" value="nordlige-taurider">{$t['filter_northern_taurids']}</label>
            <label><input type="radio" name="eventFilter" value="leonider">{$t['filter_leonids']}</label>
            <label><input type="radio" name="eventFilter" value="geminider">{$t['filter_geminids']}</label>
        </fieldset>
        <div class="filter-row-secondary" style="display:flex;flex-wrap:wrap;gap:12px;align-items:stretch;justify-content:center;margin-top:6px;">
            <fieldset style="flex:1 1 240px;margin:0;">
                <legend>{$t['display_options_header']}</legend>
                <label><input type="radio" name="displayChoice" value="none" checked>{$t['display_no_images']}</label>
                <label><input type="radio" name="displayChoice" value="unprocessed">{$t['display_unprocessed']}</label>
                <label><input type="radio" name="displayChoice" value="processed">{$t['display_processed']}</label>
                <div style="margin-top:6px;">
                    <button type="button" id="downloadJsonTar" title="{$dl['download_title']}" style="font-size:0.85em;padding:1px 8px;cursor:pointer;">{$dl['download']}</button>
                </div>
            </fieldset>
            <fieldset style="flex:1 1 260px;margin:0;">
                <legend>{$dl['header']}</legend>
                <style>
                    .dual-range-wrap { position: relative; height: 24px; margin: 4px 0 2px; user-select: none; }
                    .dual-range-track { position: absolute; left: 0; right: 0; top: 10px; height: 4px; border-radius: 2px; background: #ccc; }
                    .dual-range-fill { position: absolute; top: 7px; height: 10px; border-radius: 4px; background: #4a6fa5; cursor: grab; }
                    .dual-range-fill.dragging { cursor: grabbing; }
                    .dual-range-wrap input[type="range"] {
                        position: absolute; left: 0; top: 0; width: 100%; height: 24px; margin: 0;
                        background: transparent; pointer-events: none; -webkit-appearance: none; appearance: none;
                    }
                    .dual-range-wrap input[type="range"]::-webkit-slider-thumb {
                        -webkit-appearance: none; appearance: none; pointer-events: auto;
                        width: 14px; height: 14px; border-radius: 50%; background: #4a6fa5;
                        border: 2px solid #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.4); cursor: pointer;
                    }
                    .dual-range-wrap input[type="range"]::-moz-range-thumb {
                        pointer-events: auto; width: 14px; height: 14px; border-radius: 50%;
                        background: #4a6fa5; border: 2px solid #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.4); cursor: pointer;
                    }
                    .dual-range-bounds { display: flex; justify-content: space-between; font-size: 0.78em; color: #666; font-family: monospace; margin-bottom: 6px; }
                    body.theme-dark .dual-range-track { background: #3a4668; }
                    body.theme-dark .dual-range-fill { background: #6aa2ff; }
                    body.theme-dark .dual-range-wrap input[type="range"]::-webkit-slider-thumb { background: #6aa2ff; border-color: #161b2c; }
                    body.theme-dark .dual-range-wrap input[type="range"]::-moz-range-thumb { background: #6aa2ff; border-color: #161b2c; }
                    body.theme-dark .dual-range-bounds { color: #9aa7c7; }
                </style>
                <div class="date-range-controls" style="text-align:left;">
                    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;font-size:0.9em;">
                        <span style="display:inline-flex;align-items:center;gap:3px;">
                            <label for="dateFrom" style="margin:0;">{$dl['from']}:</label>
                            <input type="text" id="dateFrom" value="{$defaultFrom}" placeholder="YYYY-MM-DD" pattern="\d{4}-\d{2}-\d{2}" maxlength="10" style="width:82px;font-family:monospace;font-size:0.95em;padding:1px 4px;">
                            <button type="button" class="date-pick-btn" data-target="dateFrom" title="{$dl['from']}" style="padding:1px 4px;cursor:pointer;line-height:1;">&#128197;</button>
                            <input type="date" id="dateFromPicker" value="{$defaultFrom}" tabindex="-1" aria-hidden="true" style="position:absolute;opacity:0;width:0;height:0;pointer-events:none;">
                        </span>
                        <span style="display:inline-flex;align-items:center;gap:3px;">
                            <label for="dateTo" style="margin:0;">{$dl['to']}:</label>
                            <input type="text" id="dateTo" value="{$defaultTo}" placeholder="YYYY-MM-DD" pattern="\d{4}-\d{2}-\d{2}" maxlength="10" style="width:82px;font-family:monospace;font-size:0.95em;padding:1px 4px;">
                            <button type="button" class="date-pick-btn" data-target="dateTo" title="{$dl['to']}" style="padding:1px 4px;cursor:pointer;line-height:1;">&#128197;</button>
                            <input type="date" id="dateToPicker" value="{$defaultTo}" tabindex="-1" aria-hidden="true" style="position:absolute;opacity:0;width:0;height:0;pointer-events:none;">
                        </span>
                        <span class="date-presets" style="display:inline-flex;gap:4px;flex-wrap:wrap;margin-left:auto;">
                            <button type="button" data-days="7" style="font-size:0.85em;padding:1px 6px;cursor:pointer;">7d</button>
                            <button type="button" data-days="30" style="font-size:0.85em;padding:1px 6px;cursor:pointer;">30d</button>
                            <button type="button" data-days="60" style="font-size:0.85em;padding:1px 6px;cursor:pointer;">60d</button>
                            <button type="button" data-days="150" style="font-size:0.85em;padding:1px 6px;cursor:pointer;">150d</button>
                        </span>
                    </div>
                    <div class="dual-range-wrap">
                        <div class="dual-range-track"></div>
                        <div class="dual-range-fill" id="dateSliderFill"></div>
                        <input type="range" id="dateSliderFrom" min="0" max="180" value="0" aria-label="{$dl['from']}">
                        <input type="range" id="dateSliderTo" min="0" max="180" value="180" aria-label="{$dl['to']}">
                    </div>
                    <div class="dual-range-bounds" style="margin-bottom:0;align-items:center;">
                        <span style="display:inline-flex;align-items:center;gap:3px;">
                            <span id="dateSliderMinLabel"></span>
                            <button type="button" id="datePanLeft1" title="-1d" style="font-size:0.95em;padding:0 5px;cursor:pointer;line-height:1.2;">&#8249;</button>
                            <button type="button" id="datePanLeft30" title="-30d" style="font-size:0.95em;padding:0 4px;cursor:pointer;line-height:1.2;">&#171;</button>
                        </span>
                        <span style="display:inline-flex;align-items:center;gap:3px;">
                            <button type="button" id="datePanRight30" title="+30d" style="font-size:0.95em;padding:0 4px;cursor:pointer;line-height:1.2;">&#187;</button>
                            <button type="button" id="datePanRight1" title="+1d" style="font-size:0.95em;padding:0 5px;cursor:pointer;line-height:1.2;">&#8250;</button>
                            <span id="dateSliderMaxLabel"></span>
                        </span>
                    </div>
                </div>
            </fieldset>
        </div>
    </div>
HTML;
}

/**
 * Builds compact event records and per-filter counts for a single month in one pass.
 * @param array $dates List of event paths for that month.
 * @param array $t The translation array.
 * @return array ['events' => [...], 'counts' => [...]]
 */
function generateMonthData($dates, $t) {
    $events = [];
    $counts = [
        'all' => 0, 'multi-station' => 0, 'candidates' => 0,
        'perseider' => 0, 'sorlige-taurider' => 0, 'nordlige-taurider' => 0,
        'leonider' => 0, 'geminider' => 0,
    ];
    $lang_prefix = ($t['lang_short'] === 'nb') ? '' : $t['lang_short'] . '_';

    foreach ($dates as $date) {
        $dateDir = basename(dirname($date));
        $timeCode = basename($date);
        $dayOfMonth = (int)substr($dateDir, 6, 2);
        // Split-event dirs like 231816_2: format the first 6 digits and drop the suffix
        $formattedTime = substr_replace(substr_replace(substr($timeCode, 0, 6), ':', 4, 0), ':', 2, 0);
        if ($t['lang_short'] === 'en') {
            $formattedTimeForDisplay = formatDayWithSuffix($dayOfMonth) . ' ' . $formattedTime;
        } else {
            $formattedTimeForDisplay = $dayOfMonth . '. ' . $formattedTime;
        }

        $isMultiStation = file_exists("{$date}/{$lang_prefix}map.jpg") || file_exists("{$date}/map.jpg");
        $eventCode = $isMultiStation ? 'm' : 's';
        $showerType = 'none';
        $counts['all']++;

        if ($isMultiStation) {
            $counts['multi-station']++;
            $tablesFile = "{$date}/{$lang_prefix}tables.html";
            if (!file_exists($tablesFile)) $tablesFile = "{$date}/tables.html";
            if (file_exists($tablesFile)) {
                $tablesContent = file_get_contents($tablesFile);
                $endAltitude = null; $entrySpeed = null; $startAltitude = null;
                if (preg_match('/(Start height|Starthøgde|Anfangshöhe|Počáteční výška|Alkukorkeus|Sākuma augstums):<\/td><td>\s*([0-9,]+)\s*km/i', $tablesContent, $m)) $startAltitude = (float)str_replace(',', '.', $m[2]);
                if (preg_match('/(End height|Slutthøgde|Endhöhe|Konečná výška|Loppukorkeus|Beigu augstums):<\/td><td>\s*([0-9,]+)\s*km/i', $tablesContent, $m)) $endAltitude = (float)str_replace(',', '.', $m[2]);
                if (preg_match('/(Entry speed|Inngangshastighet|Eintrittsgeschwindigkeit|Vstupní rychlost|Tulonopeus|Ieejas ātrums):<\/td><td>\s*([0-9,]+)\s*km\/s/i', $tablesContent, $m)) $entrySpeed = (float)str_replace(',', '.', $m[2]);
                if ($startAltitude !== null && $endAltitude !== null && $entrySpeed !== null &&
                    $startAltitude > 40 && $startAltitude < 120 &&
                    $endAltitude > 10 && $endAltitude < 40 &&
                    $entrySpeed >= 10 && $entrySpeed <= 30) {
                    $eventCode = 'c';
                    $counts['candidates']++;
                }
                if (stripos($tablesContent, 'Perseid') !== false) $showerType = 'perseider';
                elseif (stripos($tablesContent, 'taurid') !== false) {
                    if (stripos($tablesContent, 'Sørlige') !== false || stripos($tablesContent, 'Southern') !== false || stripos($tablesContent, 'Südliche') !== false || stripos($tablesContent, 'Jižní') !== false || stripos($tablesContent, 'Eteläiset') !== false || stripos($tablesContent, 'Dienvidu') !== false) $showerType = 'sorlige-taurider';
                    elseif (stripos($tablesContent, 'Nordlige') !== false || stripos($tablesContent, 'Northern') !== false || stripos($tablesContent, 'Nördliche') !== false || stripos($tablesContent, 'Severní') !== false || stripos($tablesContent, 'Pohjoiset') !== false || stripos($tablesContent, 'Ziemeļu') !== false) $showerType = 'nordlige-taurider';
                }
                elseif (stripos($tablesContent, 'Leonid') !== false) $showerType = 'leonider';
                elseif (stripos($tablesContent, 'Geminid') !== false) $showerType = 'geminider';
                if ($showerType !== 'none') $counts[$showerType]++;
            }
        }

        $locationInfo = '';
        if ($isMultiStation) {
            $locationFile = "{$date}/location.txt";
            if (file_exists($locationFile)) $locationInfo = trim(file_get_contents($locationFile));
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

        $jsonFile = '';
        $jsonCandidate = 'nmn_' . $dateDir . '_' . substr($timeCode, 0, 6) . '.json';
        if (file_exists("{$date}/{$jsonCandidate}")) {
            $jsonFile = $jsonCandidate;
        } else {
            $jsonHits = glob("{$date}/nmn_*.json") ?: [];
            if (!empty($jsonHits)) {
                sort($jsonHits);
                $jsonFile = basename($jsonHits[0]);
            }
        }

        $item = [
            'd' => $cleanDate,
            't' => $formattedTimeForDisplay,
            'e' => $eventCode,
        ];
        if ($locationInfo !== '') $item['l'] = $locationInfo;
        if ($showerType !== 'none') $item['s'] = $showerType;
        if ($jsonFile !== '') $item['j'] = $jsonFile;
        if (!empty($procList)) $item['p'] = $procList;
        if (!empty($unprocList)) $item['u'] = $unprocList;

        $events[] = $item;
    }

    return ['events' => $events, 'counts' => $counts];
}

/**
 * Generates the HTML for the main observation table.
 * @param array $tableData The structured array of event data to display.
 * @param array $t The translation array for the current language.
 * @param bool $isArchivePage Indicates if this is for a yearly archive.
 * @return string The HTML for the table.
 */
function generateEventTable($tableData, $t, $isArchivePage = false) {
    $monthNames = $t['month_names'];
    $html = "\t<table class='months-table'>\n\t\t<tr>\n";
    $monthCounter = 0;
    foreach ($tableData as $yearMonthKey => $dates) {
        $monthCounter++;
        list($year, $monthNum) = explode('-', $yearMonthKey);

        $isInitiallyVisible = ($isArchivePage || $monthCounter <= 2);
        $initialArrow = $isInitiallyVisible ? '&#9650;' : '&#9660;';

        // Write compact JSON data file for this month
        $lang_short = $t['lang_short'];
        $monthData = generateMonthData($dates, $t);
        $jsonFile = BASE_PATH . "/month-{$year}-{$monthNum}-{$lang_short}.json";
        atomic_write($jsonFile, json_encode($monthData['events'], JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE));
        $jsonUrl = "/meteor/month-data.php?month={$year}-{$monthNum}&amp;lang={$lang_short}";

        // Pre-compute per-filter counts for the minimized-count indicator
        $countAttrs = '';
        foreach ($monthData['counts'] as $filter => $cnt) {
            $countAttrs .= " data-count-{$filter}='{$cnt}'";
        }

        $html .= "\t\t\t<td class='month-cell'>\n";
        $html .= "\t\t\t\t<strong class='month-header'>" . ($monthNames[$monthNum] ?? '') . " {$year}</strong>\n";
        $html .= "\t\t\t\t<div id='month-{$year}-{$monthNum}' class='month-content' style='display: block;' data-month-json='{$jsonUrl}'></div></td>\n";
    }
    $html .= "\t\t</tr>\n\t</table>\n";
    return $html;
}

/**
 * Generates the HTML footer, including the main JavaScript for interactivity.
 * @param array $t The translation array for the current language.
 * @return string The HTML footer string.
 */
function generatePageFooter($t, $isArchivePage = false) {
    $hidden_singular = $t['hidden_singular'];
    $hidden_plural = $t['hidden_plural'];
    $show_all_label = ($t['lang_short'] === 'nb') ? 'Vis alle' : 'Show all';
    $lang_short_js = json_encode($t['lang_short']);
    $months_js = json_encode($t['month_names'], JSON_UNESCAPED_UNICODE);
    $is_archive_js = $isArchivePage ? 'true' : 'false';
    return <<<HTML
    <script>
    (function() { // Wrap everything in an IIFE to avoid global scope pollution
        if (window.filterScriptLoaded) return;
        window.filterScriptLoaded = true;

        const BATCH_SIZE = 80;
        const PLACEHOLDER_SRC = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
        const SHOW_ALL_LABEL = '{$show_all_label}';
        const LANG_SHORT = {$lang_short_js};
        const MONTH_NAMES = {$months_js};
        const IS_ARCHIVE_PAGE = {$is_archive_js};
        const monthCache = new Map();     // url -> Promise<Array> | Array
        const monthState = new WeakMap(); // contentEl -> { filtered, rendered, sentinel, showAllBtn }

        // --- Lazy image loading via IntersectionObserver ---
        const imgObserver = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    const img = entry.target;
                    const src = img.getAttribute('data-src');
                    if (src) {
                        img.src = src;
                        img.removeAttribute('data-src');
                    }
                    imgObserver.unobserve(img);
                }
            });
        }, { rootMargin: '200px' });

        // --- Infinite scroll sentinel observer per month column ---
        const sentinelObserver = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    const content = entry.target.parentElement;
                    if (content && content.style.display === 'block') {
                        appendNextBatch(content);
                    }
                }
            });
        }, { rootMargin: '400px' });

        function getSelectedFilter() {
            const el = document.querySelector('input[name="eventFilter"]:checked');
            return el ? el.value : 'multi-station';
        }

        function getSelectedDisplay() {
            const el = document.querySelector('input[name="displayChoice"]:checked');
            return el ? el.value : 'none';
        }

        function parseIsoDate(str) {
            const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec((str || '').trim());
            return m ? (m[1] + m[2] + m[3]) : '';
        }

        function getDateRange() {
            const fromEl = document.getElementById('dateFrom');
            const toEl = document.getElementById('dateTo');
            const from = parseIsoDate(fromEl ? fromEl.value : '');
            const to = parseIsoDate(toEl ? toEl.value : '');
            return { from, to };
        }

        function matchesDateRange(ev, range) {
            if (!range.from && !range.to) return true;
            const d = ev.d.slice(0, 8);
            if (range.from && d < range.from) return false;
            if (range.to && d > range.to) return false;
            return true;
        }

        function monthOverlapsRange(monthId, range) {
            if (!range.from && !range.to) return true;
            const m = /^month-(\d{4})-(\d{2})$/.exec(monthId || '');
            if (!m) return true;
            const start = m[1] + m[2] + '01';
            const end = m[1] + m[2] + '31';
            if (range.from && end < range.from) return false;
            if (range.to && start > range.to) return false;
            return true;
        }

        function setMonthVisibility(cell, visible) {
            const content = cell.querySelector('.month-content');
            const icon = cell.querySelector('.toggle-icon');
            const countSpan = cell.querySelector('.minimized-count');
            if (!content) return;
            content.style.display = visible ? 'block' : 'none';
            if (icon) icon.innerHTML = visible ? '&#9650;' : '&#9660;';
            if (countSpan) countSpan.style.display = visible ? 'none' : 'block';
        }

        function syncMonthsToDateRange() {
            const range = getDateRange();
            if (!range.from && !range.to) return;
            document.querySelectorAll('.month-cell').forEach(cell => {
                const content = cell.querySelector('.month-content');
                if (!content) return;
                setMonthVisibility(cell, monthOverlapsRange(content.id, range));
            });
        }

        function matchesFilter(ev, filter) {
            const isMulti = (ev.e === 'm' || ev.e === 'c');
            switch (filter) {
                case 'all': return true;
                case 'multi-station': return isMulti;
                case 'candidates': return ev.e === 'c';
                case 'perseider':
                case 'sorlige-taurider':
                case 'nordlige-taurider':
                case 'leonider':
                case 'geminider':
                    return isMulti && ev.s === filter;
                default:
                    return false;
            }
        }

        function buildEventNode(ev, displayChoice) {
            const container = document.createElement('div');
            container.className = 'event-container';

            const header = document.createElement('div');
            header.className = 'event-header';

            const link = document.createElement('a');
            link.href = '/meteor/' + ev.d + '/';
            const linkClass = ev.e === 'c' ? 'low-altitude' : (ev.e === 'm' ? 'normal-altitude' : 'unknown-altitude');
            link.className = 'observation-link ' + linkClass;

            const timeSpan = document.createElement('span');
            timeSpan.textContent = ev.t;
            link.appendChild(timeSpan);

            if (ev.l) {
                const loc = document.createElement('small');
                loc.className = 'location-details';
                loc.textContent = ev.l;
                link.appendChild(loc);
            }
            header.appendChild(link);

            if (ev.j) {
                const jsonLink = document.createElement('a');
                jsonLink.href = '/meteor/' + ev.d + '/' + ev.j;
                jsonLink.className = 'json-link';
                jsonLink.title = 'JSON';
                jsonLink.setAttribute('aria-label', 'JSON');
                header.appendChild(jsonLink);
            }
            container.appendChild(header);

            if (displayChoice !== 'none') {
                const isProc = (displayChoice === 'processed');
                const cams = isProc ? ev.p : ev.u;
                if (cams && cams.length > 0) {
                    const media = document.createElement('div');
                    media.className = 'media-container ' + (isProc ? 'processed-images' : 'unprocessed-images');
                    const imgName = isProc ? '/fireball.jpg' : '/fireball_orig.jpg';
                    const vidName = isProc ? '/fireball.webm' : '/fireball_orig.webm';
                    const altText = isProc ? 'Processed fireball image' : 'Unprocessed fireball image';

                    for (let i = 0; i < cams.length; i++) {
                        const camEntry = cams[i];
                        const camPath = camEntry[0];
                        const hasVid = camEntry.length > 1 && camEntry[1] === 1;
                        const swap = document.createElement('div');
                        swap.className = 'media-swap-container';
                        const img = document.createElement('img');
                        img.src = PLACEHOLDER_SRC;
                        img.setAttribute('data-src', '/meteor/' + ev.d + '/' + camPath + imgName);
                        img.width = 256;
                        img.height = 72;
                        img.loading = 'lazy';
                        img.alt = altText;
                        if (hasVid) {
                            img.setAttribute('data-videosrc', '/meteor/' + ev.d + '/' + camPath + vidName);
                        }
                        swap.appendChild(img);
                        media.appendChild(swap);
                        imgObserver.observe(img);
                    }
                    container.appendChild(media);
                    const hr = document.createElement('hr');
                    hr.className = 'image-separator';
                    container.appendChild(hr);
                }
            }
            return container;
        }

        function appendNextBatch(content, count) {
            const st = monthState.get(content);
            if (!st || st.rendered >= st.filtered.length) return;
            const displayChoice = getSelectedDisplay();
            const end = Math.min(st.rendered + (count || BATCH_SIZE), st.filtered.length);
            const frag = document.createDocumentFragment();
            for (let i = st.rendered; i < end; i++) {
                frag.appendChild(buildEventNode(st.filtered[i], displayChoice));
            }
            content.insertBefore(frag, st.showAllBtn);
            st.rendered = end;
            updateLoadControls(st);
        }

        function updateLoadControls(st) {
            const remaining = st.filtered.length - st.rendered;
            if (remaining > 0) {
                st.showAllBtn.textContent = SHOW_ALL_LABEL + ' (+' + remaining + ')';
                st.showAllBtn.style.display = 'inline-block';
                st.sentinel.style.display = 'block';
            } else {
                st.showAllBtn.style.display = 'none';
                st.sentinel.style.display = 'none';
                sentinelObserver.unobserve(st.sentinel);
            }
        }

        function renderMonth(content, events) {
            const prev = monthState.get(content);
            if (prev && prev.sentinel) sentinelObserver.unobserve(prev.sentinel);

            const filter = getSelectedFilter();
            const range = getDateRange();
            const filtered = events.filter(ev => matchesFilter(ev, filter) && matchesDateRange(ev, range));
            content.innerHTML = '';

            const showAllBtn = document.createElement('button');
            showAllBtn.type = 'button';
            showAllBtn.className = 'show-all-btn';
            showAllBtn.style.cssText = 'display:none;margin:6px auto;padding:3px 8px;font-size:0.8em;cursor:pointer;';
            showAllBtn.addEventListener('click', () => {
                const st = monthState.get(content);
                if (st) appendNextBatch(content, st.filtered.length - st.rendered);
            });

            const sentinel = document.createElement('div');
            sentinel.className = 'scroll-sentinel';
            sentinel.style.height = '1px';

            content.appendChild(showAllBtn);
            content.appendChild(sentinel);

            const st = { filtered, rendered: 0, sentinel, showAllBtn };
            monthState.set(content, st);

            appendNextBatch(content, BATCH_SIZE);
            if (st.rendered < st.filtered.length) {
                sentinelObserver.observe(sentinel);
            }
        }

        function loadMonthData(url) {
            if (!monthCache.has(url)) {
                monthCache.set(url, fetch(url).then(r => {
                    if (!r.ok) throw new Error('HTTP ' + r.status);
                    return r.json();
                }));
            }
            return Promise.resolve(monthCache.get(url));
        }

        function ensureMonthRendered(content) {
            const url = content.getAttribute('data-month-json');
            if (!url) return;
            loadMonthData(url)
                .then(events => {
                    monthCache.set(url, events);
                    if (content.style.display === 'block') {
                        renderMonth(content, events);
                    }
                })
                .catch(() => {});
        }

        function applyStateToVisibleMonths() {
            const showImages = getSelectedDisplay() !== 'none';
            document.body.classList.toggle('images-are-shown', showImages);
            document.querySelectorAll('.month-content').forEach(content => {
                if (content.style.display !== 'none') {
                    ensureMonthRendered(content);
                }
            });
        }

        // --- Setup Listeners for Clicks, Changes, Hovers ---
        document.addEventListener('DOMContentLoaded', function() {
            document.querySelectorAll('input[name="eventFilter"]').forEach(radio =>
                radio.addEventListener('change', applyStateToVisibleMonths)
            );
            document.querySelectorAll('input[name="displayChoice"]').forEach(radio =>
                radio.addEventListener('change', applyStateToVisibleMonths)
            );

            const dateFromEl = document.getElementById('dateFrom');
            const dateToEl = document.getElementById('dateTo');
            const dateFromPicker = document.getElementById('dateFromPicker');
            const dateToPicker = document.getElementById('dateToPicker');
            const sliderFrom = document.getElementById('dateSliderFrom');
            const sliderTo = document.getElementById('dateSliderTo');
            const sliderFill = document.getElementById('dateSliderFill');
            const sliderMinLabel = document.getElementById('dateSliderMinLabel');
            const sliderMaxLabel = document.getElementById('dateSliderMaxLabel');
            const panLeft30Btn = document.getElementById('datePanLeft30');
            const panLeft1Btn = document.getElementById('datePanLeft1');
            const panRight1Btn = document.getElementById('datePanRight1');
            const panRight30Btn = document.getElementById('datePanRight30');

            const DAY_MS = 86400000;
            const MAX_SPAN_DAYS = 150;
            const WINDOW_DAYS = 180;
            const EARLIEST_MS = Date.UTC(2015, 2, 15); // 2015-03-15

            const nowDate = new Date();
            const TODAY_MS = Date.UTC(nowDate.getUTCFullYear(), nowDate.getUTCMonth(), nowDate.getUTCDate());

            // Remember pre-generated static month JSON URLs and default header text
            const staticMonthUrls = new Map();
            const initialMonthIds = [];
            document.querySelectorAll('.month-content').forEach(el => {
                const u = el.getAttribute('data-month-json');
                if (el.id && u) {
                    staticMonthUrls.set(el.id, u);
                    initialMonthIds.push(el.id);
                }
            });
            const yearHeaderEl = document.querySelector('.year-header');
            const defaultYearHeaderText = yearHeaderEl ? yearHeaderEl.textContent : '';

            let sliderMinMs = TODAY_MS - WINDOW_DAYS * DAY_MS;
            let sliderMaxMs = TODAY_MS;
            let sliderMaxDays = WINDOW_DAYS;
            let hardMinMs = EARLIEST_MS;
            let hardMaxMs = TODAY_MS;

            function isoToUtcMs(iso) {
                const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec((iso || '').trim());
                if (!m) return null;
                return Date.UTC(parseInt(m[1], 10), parseInt(m[2], 10) - 1, parseInt(m[3], 10));
            }
            function utcMsToIso(ms) {
                return new Date(ms).toISOString().slice(0, 10);
            }

            (function initSliderBounds() {
                const monthIds = Array.from(document.querySelectorAll('.month-content'))
                    .map(el => /^month-(\d{4})-(\d{2})$/.exec(el.id || ''))
                    .filter(Boolean)
                    .map(m => ({ y: parseInt(m[1], 10), mo: parseInt(m[2], 10) }));
                if (IS_ARCHIVE_PAGE && monthIds.length) {
                    monthIds.sort((a, b) => (a.y - b.y) || (a.mo - b.mo));
                    const first = monthIds[0];
                    const last = monthIds[monthIds.length - 1];
                    hardMinMs = Date.UTC(first.y, first.mo - 1, 1);
                    hardMaxMs = Date.UTC(last.y, last.mo, 0);
                    sliderMinMs = hardMinMs;
                    sliderMaxMs = hardMaxMs;
                } else {
                    hardMinMs = EARLIEST_MS;
                    hardMaxMs = TODAY_MS;
                    sliderMaxMs = TODAY_MS;
                    sliderMinMs = Math.max(hardMinMs, sliderMaxMs - WINDOW_DAYS * DAY_MS);
                }
                sliderMaxDays = Math.max(1, Math.round((sliderMaxMs - sliderMinMs) / DAY_MS));
                updateSliderChrome();
            })();

            function updateSliderChrome() {
                if (sliderFrom) { sliderFrom.min = '0'; sliderFrom.max = String(sliderMaxDays); }
                if (sliderTo) { sliderTo.min = '0'; sliderTo.max = String(sliderMaxDays); }
                if (sliderMinLabel) sliderMinLabel.textContent = utcMsToIso(sliderMinMs);
                if (sliderMaxLabel) sliderMaxLabel.textContent = utcMsToIso(sliderMaxMs);
            }

            function updatePanButtons() {
                const fromMs = isoToUtcMs(dateFromEl ? dateFromEl.value : '');
                const toMs = isoToUtcMs(dateToEl ? dateToEl.value : '');
                if (panLeft30Btn) panLeft30Btn.disabled = (fromMs !== null && fromMs <= hardMinMs);
                if (panLeft1Btn) panLeft1Btn.disabled = (fromMs !== null && fromMs <= hardMinMs);
                if (panRight1Btn) panRight1Btn.disabled = (toMs !== null && toMs >= hardMaxMs);
                if (panRight30Btn) panRight30Btn.disabled = (toMs !== null && toMs >= hardMaxMs);
            }

            function clampAndEnforceSpan(fromMs, toMs, anchor) {
                if (fromMs === null && toMs === null) return { fromMs: null, toMs: null };
                if (fromMs === null) fromMs = Math.max(hardMinMs, toMs - MAX_SPAN_DAYS * DAY_MS);
                if (toMs === null) toMs = Math.min(hardMaxMs, fromMs + MAX_SPAN_DAYS * DAY_MS);
                fromMs = Math.max(hardMinMs, Math.min(hardMaxMs, fromMs));
                toMs = Math.max(hardMinMs, Math.min(hardMaxMs, toMs));
                if (fromMs > toMs) {
                    if (anchor === 'from') toMs = fromMs;
                    else fromMs = toMs;
                }
                if (!IS_ARCHIVE_PAGE && (toMs - fromMs) > MAX_SPAN_DAYS * DAY_MS) {
                    if (anchor === 'from') {
                        toMs = Math.min(hardMaxMs, fromMs + MAX_SPAN_DAYS * DAY_MS);
                    } else {
                        fromMs = Math.max(hardMinMs, toMs - MAX_SPAN_DAYS * DAY_MS);
                    }
                }
                return { fromMs, toMs };
            }

            function ensureWindowContains(fromMs, toMs) {
                if (IS_ARCHIVE_PAGE || fromMs === null || toMs === null) return;
                if (fromMs < sliderMinMs || toMs > sliderMaxMs) {
                    const spanDays = Math.round((toMs - fromMs) / DAY_MS);
                    const padDays = Math.max(0, Math.floor((WINDOW_DAYS - spanDays) / 2));
                    let newMin = fromMs - padDays * DAY_MS;
                    let newMax = newMin + WINDOW_DAYS * DAY_MS;
                    if (newMax > hardMaxMs) {
                        newMax = hardMaxMs;
                        newMin = Math.max(hardMinMs, newMax - WINDOW_DAYS * DAY_MS);
                    }
                    if (newMin < hardMinMs) {
                        newMin = hardMinMs;
                        newMax = Math.min(hardMaxMs, newMin + WINDOW_DAYS * DAY_MS);
                    }
                    sliderMinMs = newMin;
                    sliderMaxMs = newMax;
                    sliderMaxDays = Math.max(1, Math.round((sliderMaxMs - sliderMinMs) / DAY_MS));
                    updateSliderChrome();
                }
            }

            function updateSliderFill() {
                if (!sliderFrom || !sliderTo || !sliderFill || sliderMaxDays <= 0) return;
                const a = parseInt(sliderFrom.value, 10);
                const b = parseInt(sliderTo.value, 10);
                const leftPct = (a / sliderMaxDays) * 100;
                const rightPct = (b / sliderMaxDays) * 100;
                sliderFill.style.left = leftPct + '%';
                sliderFill.style.width = Math.max(0, rightPct - leftPct) + '%';
                sliderFrom.style.zIndex = (a >= sliderMaxDays - 1) ? '4' : '3';
                sliderTo.style.zIndex = '3';
            }

            function setDateInputs(fromMs, toMs) {
                const fromIso = fromMs !== null ? utcMsToIso(fromMs) : '';
                const toIso = toMs !== null ? utcMsToIso(toMs) : '';
                if (dateFromEl) dateFromEl.value = fromIso;
                if (dateToEl) dateToEl.value = toIso;
                if (dateFromPicker) dateFromPicker.value = fromIso;
                if (dateToPicker) dateToPicker.value = toIso;
            }

            function syncSliderFromInputs() {
                if (!sliderFrom || !sliderTo || sliderMinMs === null) return;
                const fromMs = isoToUtcMs(dateFromEl ? dateFromEl.value : '');
                const toMs = isoToUtcMs(dateToEl ? dateToEl.value : '');
                ensureWindowContains(fromMs, toMs);
                let a = fromMs !== null ? Math.round((fromMs - sliderMinMs) / DAY_MS) : 0;
                let b = toMs !== null ? Math.round((toMs - sliderMinMs) / DAY_MS) : sliderMaxDays;
                a = Math.max(0, Math.min(sliderMaxDays, a));
                b = Math.max(0, Math.min(sliderMaxDays, b));
                if (a > b) a = b;
                sliderFrom.value = String(a);
                sliderTo.value = String(b);
                updateSliderFill();
                updatePanButtons();
            }

            function rebuildMonthColumnsIfNeeded() {
                if (IS_ARCHIVE_PAGE) return;
                const fromMs = isoToUtcMs(dateFromEl ? dateFromEl.value : '');
                const toMs = isoToUtcMs(dateToEl ? dateToEl.value : '');
                if (fromMs === null || toMs === null) return;

                const months = [];
                const dStart = new Date(fromMs);
                const dEnd = new Date(toMs);
                let y = dEnd.getUTCFullYear();
                let mo = dEnd.getUTCMonth() + 1;
                const minY = dStart.getUTCFullYear();
                const minMo = dStart.getUTCMonth() + 1;
                while (y > minY || (y === minY && mo >= minMo)) {
                    const moStr = mo < 10 ? ('0' + mo) : String(mo);
                    months.push({ y, moStr, id: 'month-' + y + '-' + moStr });
                    mo--;
                    if (mo === 0) { mo = 12; y--; }
                    if (months.length > 7) break;
                }

                const targetIds = months.map(m => m.id);

                if (yearHeaderEl) {
                    yearHeaderEl.textContent = utcMsToIso(fromMs) + ' \u2013 ' + utcMsToIso(toMs);
                }

                const existingIds = Array.from(document.querySelectorAll('.month-content')).map(el => el.id);
                if (existingIds.length === targetIds.length && existingIds.every((id, i) => id === targetIds[i])) {
                    return;
                }

                const tbodyRow = document.querySelector('.months-table tr');
                if (!tbodyRow) return;
                tbodyRow.innerHTML = '';
                targetIds.forEach(id => {
                    const m = /^month-(\d{4})-(\d{2})$/.exec(id);
                    if (!m) return;
                    const yr = m[1], moStr = m[2];
                    const monthTitle = (MONTH_NAMES[moStr] || moStr) + ' ' + yr;
                    const jsonUrl = staticMonthUrls.has(id)
                        ? staticMonthUrls.get(id)
                        : ('/meteor/month-data.php?month=' + yr + '-' + moStr + '&lang=' + LANG_SHORT);

                    const td = document.createElement('td');
                    td.className = 'month-cell';

                    const header = document.createElement('strong');
                    header.className = 'month-header';
                    header.textContent = monthTitle;

                    const content = document.createElement('div');
                    content.id = id;
                    content.className = 'month-content';
                    content.style.display = 'block';
                    content.setAttribute('data-month-json', jsonUrl);

                    td.appendChild(header);
                    td.appendChild(content);
                    tbodyRow.appendChild(td);
                });
            }

            function onDateRangeChanged() {
                rebuildMonthColumnsIfNeeded();
                applyStateToVisibleMonths();
            }
            window._nmnRefreshTable = onDateRangeChanged;

            let sliderTimer = null;
            function scheduleRangeUpdate(delay) {
                clearTimeout(sliderTimer);
                sliderTimer = setTimeout(onDateRangeChanged, delay);
            }

            function applyDates(fromMs, toMs, anchor, delay) {
                const res = clampAndEnforceSpan(fromMs, toMs, anchor);
                setDateInputs(res.fromMs, res.toMs);
                syncSliderFromInputs();
                if (delay > 0) scheduleRangeUpdate(delay);
                else { clearTimeout(sliderTimer); onDateRangeChanged(); }
            }

            // Edge-panning when user drags past left or right end of slider
            let activeThumb = null;
            let edgePanInterval = null;
            let edgePanTicks = 0;

            function stopEdgePan() {
                if (edgePanInterval) {
                    clearInterval(edgePanInterval);
                    edgePanInterval = null;
                }
                edgePanTicks = 0;
            }

            function startEdgePan(dir) {
                if (edgePanInterval || IS_ARCHIVE_PAGE) return;
                edgePanTicks = 0;
                edgePanInterval = setInterval(() => {
                    edgePanTicks++;
                    const stepDays = Math.min(14, 3 + Math.floor(edgePanTicks / 3));
                    let fromMs = isoToUtcMs(dateFromEl ? dateFromEl.value : '');
                    let toMs = isoToUtcMs(dateToEl ? dateToEl.value : '');
                    if (dir === 'left') {
                        if (sliderMinMs <= hardMinMs) { stopEdgePan(); return; }
                        const shift = Math.min(stepDays * DAY_MS, sliderMinMs - hardMinMs);
                        sliderMinMs -= shift;
                        sliderMaxMs = sliderMinMs + WINDOW_DAYS * DAY_MS;
                        fromMs = sliderMinMs;
                        if (toMs !== null && (toMs - fromMs) > MAX_SPAN_DAYS * DAY_MS) {
                            toMs = fromMs + MAX_SPAN_DAYS * DAY_MS;
                        }
                        updateSliderChrome();
                        setDateInputs(fromMs, toMs);
                        syncSliderFromInputs();
                        scheduleRangeUpdate(180);
                    } else if (dir === 'right') {
                        if (sliderMaxMs >= hardMaxMs) { stopEdgePan(); return; }
                        const shift = Math.min(stepDays * DAY_MS, hardMaxMs - sliderMaxMs);
                        sliderMaxMs += shift;
                        sliderMinMs = Math.max(hardMinMs, sliderMaxMs - WINDOW_DAYS * DAY_MS);
                        toMs = sliderMaxMs;
                        if (fromMs !== null && (toMs - fromMs) > MAX_SPAN_DAYS * DAY_MS) {
                            fromMs = toMs - MAX_SPAN_DAYS * DAY_MS;
                        }
                        updateSliderChrome();
                        setDateInputs(fromMs, toMs);
                        syncSliderFromInputs();
                        scheduleRangeUpdate(180);
                    }
                }, 85);
            }

            function onSliderInput(moved) {
                if (!sliderFrom || !sliderTo || sliderMinMs === null) return;
                let a = parseInt(sliderFrom.value, 10);
                let b = parseInt(sliderTo.value, 10);
                if (a > b) {
                    if (moved === 'from') b = a;
                    else a = b;
                }
                if (!IS_ARCHIVE_PAGE && (b - a) > MAX_SPAN_DAYS) {
                    if (moved === 'from') b = a + MAX_SPAN_DAYS;
                    else a = b - MAX_SPAN_DAYS;
                }
                sliderFrom.value = String(a);
                sliderTo.value = String(b);
                const fromMs = sliderMinMs + a * DAY_MS;
                const toMs = sliderMinMs + b * DAY_MS;
                setDateInputs(fromMs, toMs);
                updateSliderFill();
                updatePanButtons();

                if (moved === 'from' && a <= 0 && activeThumb === 'from' && sliderMinMs > hardMinMs) {
                    startEdgePan('left');
                } else if (moved === 'to' && b >= sliderMaxDays && activeThumb === 'to' && sliderMaxMs < hardMaxMs) {
                    startEdgePan('right');
                } else {
                    stopEdgePan();
                }
                scheduleRangeUpdate(140);
            }

            if (sliderFrom) {
                sliderFrom.addEventListener('pointerdown', () => { activeThumb = 'from'; });
                sliderFrom.addEventListener('input', () => onSliderInput('from'));
                sliderFrom.addEventListener('change', () => { stopEdgePan(); clearTimeout(sliderTimer); onDateRangeChanged(); });
            }
            if (sliderTo) {
                sliderTo.addEventListener('pointerdown', () => { activeThumb = 'to'; });
                sliderTo.addEventListener('input', () => onSliderInput('to'));
                sliderTo.addEventListener('change', () => { stopEdgePan(); clearTimeout(sliderTimer); onDateRangeChanged(); });
            }

            // --- Click-and-drag the fill between the endpoints to shift the whole interval ---
            if (sliderFill && sliderFrom && sliderTo && sliderMinMs !== null) {
                let isDraggingRange = false;
                let dragStartX = 0;
                let dragStartA = 0;
                let dragStartB = 0;

                function shiftRangeByDays(deltaDays) {
                    if (sliderMinMs === null) return;
                    const span = dragStartB - dragStartA;
                    let newA = dragStartA + deltaDays;
                    if (newA < 0 && sliderMinMs > hardMinMs) {
                        const shiftMs = Math.min(-newA * DAY_MS, sliderMinMs - hardMinMs);
                        sliderMinMs -= shiftMs;
                        sliderMaxMs -= shiftMs;
                        const shiftDays = shiftMs / DAY_MS;
                        dragStartA += shiftDays;
                        dragStartB += shiftDays;
                        newA = dragStartA + deltaDays;
                        updateSliderChrome();
                    } else if (newA > sliderMaxDays - span && sliderMaxMs < hardMaxMs) {
                        const overDays = newA - (sliderMaxDays - span);
                        const shiftMs = Math.min(overDays * DAY_MS, hardMaxMs - sliderMaxMs);
                        sliderMinMs += shiftMs;
                        sliderMaxMs += shiftMs;
                        const shiftDays = shiftMs / DAY_MS;
                        dragStartA -= shiftDays;
                        dragStartB -= shiftDays;
                        newA = dragStartA + deltaDays;
                        updateSliderChrome();
                    }
                    newA = Math.max(0, Math.min(sliderMaxDays - span, Math.round(newA)));
                    const newB = newA + span;
                    sliderFrom.value = String(newA);
                    sliderTo.value = String(newB);
                    const fromMs = sliderMinMs + newA * DAY_MS;
                    const toMs = sliderMinMs + newB * DAY_MS;
                    setDateInputs(fromMs, toMs);
                    updateSliderFill();
                    updatePanButtons();
                }

                sliderFill.addEventListener('pointerdown', function(e) {
                    e.preventDefault();
                    isDraggingRange = true;
                    activeThumb = 'range';
                    dragStartX = e.clientX;
                    dragStartA = parseInt(sliderFrom.value, 10);
                    dragStartB = parseInt(sliderTo.value, 10);
                    sliderFill.classList.add('dragging');
                    sliderFill.setPointerCapture(e.pointerId);
                });

                sliderFill.addEventListener('pointermove', function(e) {
                    if (!isDraggingRange || sliderMinMs === null) return;
                    const trackWidth = this.parentElement ? this.parentElement.clientWidth : 1;
                    if (trackWidth <= 0) return;
                    const dx = e.clientX - dragStartX;
                    const deltaDays = Math.round((dx / trackWidth) * sliderMaxDays);
                    if (deltaDays !== 0) {
                        shiftRangeByDays(deltaDays);
                        scheduleRangeUpdate(140);
                    }
                });

                function endRangeDrag(e) {
                    if (!isDraggingRange) return;
                    isDraggingRange = false;
                    activeThumb = null;
                    sliderFill.classList.remove('dragging');
                    try { sliderFill.releasePointerCapture(e.pointerId); } catch (_) {}
                    clearTimeout(sliderTimer);
                    onDateRangeChanged();
                }
                sliderFill.addEventListener('pointerup', endRangeDrag);
                sliderFill.addEventListener('pointercancel', endRangeDrag);
            }

            window.addEventListener('pointerup', () => { activeThumb = null; stopEdgePan(); });
            window.addEventListener('pointercancel', () => { activeThumb = null; stopEdgePan(); });

            function nudgeEdge(which, deltaDays) {
                let fromMs = isoToUtcMs(dateFromEl ? dateFromEl.value : '');
                let toMs = isoToUtcMs(dateToEl ? dateToEl.value : '');
                if (fromMs === null) fromMs = sliderMinMs;
                if (toMs === null) toMs = sliderMaxMs;
                if (which === 'from') {
                    applyDates(fromMs + deltaDays * DAY_MS, toMs, 'from', 0);
                } else {
                    applyDates(fromMs, toMs + deltaDays * DAY_MS, 'to', 0);
                }
            }
            if (panLeft30Btn) panLeft30Btn.addEventListener('click', () => nudgeEdge('from', -30));
            if (panLeft1Btn) panLeft1Btn.addEventListener('click', () => nudgeEdge('from', -1));
            if (panRight1Btn) panRight1Btn.addEventListener('click', () => nudgeEdge('to', 1));
            if (panRight30Btn) panRight30Btn.addEventListener('click', () => nudgeEdge('to', 30));

            const downloadJsonTarBtn = document.getElementById('downloadJsonTar');
            if (downloadJsonTarBtn) downloadJsonTarBtn.addEventListener('click', () => {
                const f = dateFromEl ? dateFromEl.value.trim() : '';
                const t = dateToEl ? dateToEl.value.trim() : '';
                if (!/^\d{4}-\d{2}-\d{2}$/.test(f) || !/^\d{4}-\d{2}-\d{2}$/.test(t)) return;
                window.location.href = 'json-tar.php?from=' + encodeURIComponent(f) + '&to=' + encodeURIComponent(t);
            });

            if (dateFromEl) dateFromEl.addEventListener('change', () => {
                applyDates(isoToUtcMs(dateFromEl.value), isoToUtcMs(dateToEl ? dateToEl.value : ''), 'from', 0);
            });
            if (dateToEl) dateToEl.addEventListener('change', () => {
                applyDates(isoToUtcMs(dateFromEl ? dateFromEl.value : ''), isoToUtcMs(dateToEl.value), 'to', 0);
            });
            if (dateFromPicker) dateFromPicker.addEventListener('change', () => {
                applyDates(isoToUtcMs(dateFromPicker.value), isoToUtcMs(dateToEl ? dateToEl.value : ''), 'from', 0);
            });
            if (dateToPicker) dateToPicker.addEventListener('change', () => {
                applyDates(isoToUtcMs(dateFromEl ? dateFromEl.value : ''), isoToUtcMs(dateToPicker.value), 'to', 0);
            });
            document.querySelectorAll('.date-pick-btn').forEach(btn => {
                btn.addEventListener('click', function() {
                    const targetId = this.getAttribute('data-target');
                    const picker = document.getElementById(targetId + 'Picker');
                    if (!picker) return;
                    if (dateFromPicker && dateFromEl && parseIsoDate(dateFromEl.value)) dateFromPicker.value = dateFromEl.value.trim();
                    if (dateToPicker && dateToEl && parseIsoDate(dateToEl.value)) dateToPicker.value = dateToEl.value.trim();
                    if (typeof picker.showPicker === 'function') {
                        picker.showPicker();
                    } else {
                        picker.focus();
                        picker.click();
                    }
                });
            });
            document.querySelectorAll('.date-presets button[data-days]').forEach(btn => {
                btn.addEventListener('click', function() {
                    const days = parseInt(this.getAttribute('data-days'), 10);
                    if (days > 0) {
                        const endMs = IS_ARCHIVE_PAGE ? hardMaxMs : TODAY_MS;
                        const startMs = Math.max(hardMinMs, endMs - Math.min(days, MAX_SPAN_DAYS) * DAY_MS);
                        applyDates(startMs, endMs, 'to', 0);
                    }
                });
            });
            syncSliderFromInputs();
            onDateRangeChanged();

            document.body.addEventListener('mouseover', function(e) {
                const container = e.target.closest('.media-swap-container');
                if (container) {
                    const img = container.querySelector('img');
                    let video = container.querySelector('video');
                    if (!video && img && img.hasAttribute('data-videosrc')) {
                        video = document.createElement('video');
                        video.src = img.getAttribute('data-videosrc');
                        video.style.width = img.clientWidth + 'px';
                        video.style.height = img.clientHeight + 'px';
                        video.loop = true;
                        video.muted = true;
                        video.playsInline = true;
                        video.style.display = 'none';
                        container.appendChild(video);
                    }
                    if (img && video) {
                        img.style.display = 'none';
                        video.style.display = 'inline-block';
                        video.play().catch(error => {});
                    }
                }
            });

            document.body.addEventListener('mouseout', function(e) {
                const container = e.target.closest('.media-swap-container');
                if (container) {
                    const img = container.querySelector('img');
                    const video = container.querySelector('video');
                    if (img && video) {
                        video.pause();
                        video.style.display = 'none';
                        img.style.display = 'inline-block';
                    }
                }
            });
        });

        // 'pageshow' fires on both initial load and bfcache restore
        window.addEventListener('pageshow', function() {
            if (typeof window._nmnRefreshTable === 'function') {
                window._nmnRefreshTable();
            } else {
                applyStateToVisibleMonths();
            }
        });

    })(); // End of IIFE
    </script>
HTML;
}

/**
 * Generates the complete HTML for a yearly archive page.
 * @param int $targetYear The year for the page title.
 * @param string $part The archive part ('a' or 'b').
 * @param array $t The translation array for the current language.
 * @return string The HTML header string.
 */
function generateArchivePageHeader($targetYear, $part, $t) {
    global $translations;

    $titleSuffix = ($part === 'a') ? $t['archive_part1_title'] : $t['archive_part2_title'];
    $pageTitle = sprintf($t['archive_title_for_year'], $targetYear) . ' ' . $titleSuffix;
    $mainTitle = htmlspecialchars($pageTitle);
    $backLinkText = '&laquo; ' . htmlspecialchars($t['archive_back_link_text']);
    $lang = htmlspecialchars($t['lang_short']);
    
    $langSwitcherHTML = '<div class="language-switcher">';
    // *** ADDED 'fi_FI' ***
    $flags = ['nb_NO' => '🇳🇴', 'en_GB' => '🇬🇧', 'de_DE' => '🇩🇪', 'cs_CZ' => '🇨🇿', 'fi_FI' => '🇫🇮', 'lv_LV' => '🇱🇻'];
    foreach ($translations as $lang_code => $lang_t) {
        $lang_short = $lang_t['lang_short'];
        $archiveFileName = "{$targetYear}_{$lang_short}_{$part}.html";
        $langSwitcherHTML .= "<a href=\"./{$archiveFileName}\" title=\"{$lang_t['lang_name']}\">{$flags[$lang_code]}</a> ";
    }
    $langSwitcherHTML .= '</div>';

    return <<<HTML
<!DOCTYPE html>
<html lang="{$lang}">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{$mainTitle}</title>
    <link rel="stylesheet" href="theme.css">
    <style>
        body { background: #ffffff; color: #000018; font-family: Verdana, Geneva, Arial, Helvetica, sans-serif; font-size: 12px; margin: 20px; }
        .page-header { display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; margin-bottom: 10px; }
        .page-header h1 { grid-column: 1 / -1; grid-row: 1; text-align: center; margin: 0; color: #082060; }
        .theme-selector { grid-column: 1; grid-row: 1; justify-self: start; z-index: 1; }
        .language-switcher { grid-column: 3; grid-row: 1; justify-self: end; z-index: 1; }
        .language-switcher a { display: inline-block; text-decoration: none; margin: 0 2px; font-size: 1.5em; opacity: 0.7; transition: opacity 0.2s; }
        .language-switcher a:hover { opacity: 1; }

        @media screen and (max-width: 700px) {
            .page-header { grid-template-columns: 1fr 1fr; gap: 10px; }
            .page-header h1 { grid-row: 2; grid-column: 1 / -1; }
            .theme-selector { grid-row: 1; grid-column: 1; justify-self: start; }
            .language-switcher { grid-row: 1; grid-column: 2; justify-self: end; }
        }

        table { width: 100%; border-collapse: collapse; }
        td { vertical-align: top; }
        a { text-decoration: none; color: #c01010; }
        a:visited { color: #601010; }
        .filter-container { text-align: center; margin-bottom: 20px; }
        .filter-container fieldset { border: 1px solid #ccc; padding: 10px; margin: 10px; display: inline-block; vertical-align: top; }
        .filter-container legend { font-weight: bold; }
        .filter-container label { margin: 0 10px; display: block; text-align: left; }
        .months-table { border: 1px solid #ddd; }
        .month-cell { vertical-align: top; text-align: center; border: 1px solid #ddd; padding: 8px; }
        .month-header { font-weight: bold; border-bottom: 2px solid #000; margin-bottom: 5px; display: block; cursor: pointer; white-space: nowrap; }
        .month-header:hover { background-color: #f0f0f0; }
        .toggle-icon { font-size: 0.8em; margin-left: 5px; }
        .minimized-count { font-size: 0.8em; font-weight: normal; color: #666; display: block; font-style: italic; }
        .event-container { margin-bottom: 5px; padding-bottom: 5px; border-bottom: 1px solid #eee; text-align: center; }
        .event-container:last-child { border-bottom: none; }
        .event-header { display: flex; align-items: center; justify-content: center; gap: 6px; }
        .observation-link { display: block; margin: 0; padding: 0; border-bottom: none; }
        .observation-link span { display: block; }
        .location-details { font-size: 0.8em; }
        .json-link { display: inline-block; width: 20px; height: 22px; flex-shrink: 0; opacity: 0.72; text-decoration: none; background-repeat: no-repeat; background-position: center; background-size: contain; background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 26'%3E%3Cpath d='M3 1h12l6 6v18H3z' fill='%23fff' stroke='%23555' stroke-width='1.5' stroke-linejoin='round'/%3E%3Cpath d='M15 1v6h6' fill='none' stroke='%23555' stroke-width='1.5' stroke-linejoin='round'/%3E%3Crect x='1' y='12' width='22' height='10' rx='2' fill='%234a6fa5'/%3E%3Ctext x='12' y='19.5' text-anchor='middle' font-family='Arial,Helvetica,sans-serif' font-size='7.2' font-weight='bold' fill='%23fff'%3EJSON%3C/text%3E%3C/svg%3E"); }
        .json-link:hover { opacity: 1; }
        .media-container { margin-top: 5px; }
        .media-swap-container { display: inline-flex; flex-direction: column; align-items: center; gap: 5px; }
        .media-swap-container img, .media-swap-container video { margin: 2px; border: 1px solid #ccc; border-radius: 3px; width: 256px; height: 72px; object-fit: cover; object-position: center; background: #000; vertical-align: top; }
        .image-separator { display: none; border: 0; border-top: 1px solid #888; margin: 15px 0 10px 0; }
        body.images-are-shown .image-separator { display: block; }
        .observation-link.low-altitude, .observation-link.low-altitude:visited { color: red; font-weight: bold; }
        .observation-link.normal-altitude, .observation-link.normal-altitude:visited { color: black; font-weight: bold; }
        .observation-link.unlikely-altitude, .observation-link.unlikely-altitude:visited { color: grey; }
        .observation-link.unknown-altitude, .observation-link.unknown-altitude:visited { color: black; font-weight: normal; }
        .back-link { text-align: center; display: block; margin-bottom: 10px; font-size: 1.2em; }
    </style>
</head>
<body>
    <canvas id="starfield"></canvas>
    <div class="page-header">
        <div class="theme-selector">
            <span class="theme-label">{$t['theme_label']}:</span>
            <label><input type="radio" name="nmn-theme" value="classic" checked> {$t['theme_classic']}</label>
            <label><input type="radio" name="nmn-theme" value="night"> {$t['theme_night']}</label>
        </div>
        <h1>{$mainTitle}</h1>
        {$langSwitcherHTML}
    </div>
    <a href="/meteor/" class="back-link">{$backLinkText}</a>
HTML;
}

// --- Main Execution ---

if ($isYearArgProvided) {
    if (!preg_match('/^\d{4}$/', $argv[1])) {
        if ($isCliMode) {
            file_put_contents('php://stderr', "Error: Invalid argument. Please provide a 4-digit year (e.g., 2024).\n");
        }
        exit(1);
    }
    $targetYear = (int)$argv[1];

    $allEventData = gatherEventData([$targetYear]);

    foreach($translations as $lang_code => $t) {
        $lang_short = $t['lang_short'];

        // Part A: January - June
        $tableDataA = [];
        for ($m = 1; $m <= 6; $m++) {
            $monthNum = str_pad($m, 2, '0', STR_PAD_LEFT);
            if (isset($allEventData[$targetYear][$monthNum])) {
                $tableDataA["{$targetYear}-{$monthNum}"] = $allEventData[$targetYear][$monthNum];
            }
        }
        if (!empty($tableDataA)) {
            krsort($tableDataA);
            ob_start();
            echo generateArchivePageHeader($targetYear, 'a', $t);
            echo generateFilterControls($t, true);
            echo "<div class='year-container'>\n";
            echo generateEventTable($tableDataA, $t, true);
            echo "</div>\n";
            echo generatePageFooter($t, true);
            echo "\n<script src=\"theme.js\"></script>\n</body>\n</html>";
            $outputFile = BASE_PATH . "/{$targetYear}_{$lang_short}_a.html";
            atomic_write($outputFile, ob_get_clean());
        }

        // Part B: July - December
        $tableDataB = [];
        for ($m = 7; $m <= 12; $m++) {
            $monthNum = str_pad($m, 2, '0', STR_PAD_LEFT);
            if (isset($allEventData[$targetYear][$monthNum])) {
                $tableDataB["{$targetYear}-{$monthNum}"] = $allEventData[$targetYear][$monthNum];
            }
        }
        if (!empty($tableDataB)) {
            krsort($tableDataB);
            ob_start();
            echo generateArchivePageHeader($targetYear, 'b', $t);
            echo generateFilterControls($t, true);
            echo "<div class='year-container'>\n";
            echo generateEventTable($tableDataB, $t, true);
            echo "</div>\n";
            echo generatePageFooter($t, true);
            echo "\n<script src=\"theme.js\"></script>\n</body>\n</html>";
            $outputFile = BASE_PATH . "/{$targetYear}_{$lang_short}_b.html";
            atomic_write($outputFile, ob_get_clean());
        }
    }
} else {
    // CRON MAIN PAGE MODE (All languages)
    $currentYear = date('Y');
    $previousYear = $currentYear - 1;
    $allEventData = gatherEventData([$currentYear, $previousYear]);

    foreach($translations as $lang_code => $t) {
        $tableData = [];
        for ($i = 0; $i < 6; $i++) {
            $time = strtotime("-$i months");
            $year = date('Y', $time);
            $month = date('m', $time);
            if (isset($allEventData[$year][$month])) {
                $tableData["{$year}-{$month}"] = $allEventData[$year][$month];
            }
        }

        ob_start();
        if (!empty($tableData)) {
            $defaultRangeHeader = gmdate('Y-m-d', strtotime('-60 days')) . ' – ' . gmdate('Y-m-d');
            echo generateFilterControls($t);
            echo "<div class='year-container'>\n\t<div class='year-header'>{$defaultRangeHeader}</div>\n";
            echo generateEventTable($tableData, $t);
            echo "</div>\n";
            echo generatePageFooter($t);
        }
        $lang_short = $t['lang_short'];
        $outputFile = BASE_PATH . "/index-static_{$lang_short}.html";
        atomic_write($outputFile, ob_get_clean());
    }
}
