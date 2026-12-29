# Feasibility check · Music catalog search

**Brief** — Find tracks tagged with piano that run at least 90 seconds. A relaxing mood is preferred.

Source: [MTG-Jamendo metadata](https://github.com/MTG/mtg-jamendo-dataset#metadata-files-in-data).
The repository's `autotagging.tsv` points to `raw_30s_cleantags_50artists.tsv`.
Only metadata was used. The SHA-256 of the file checked on 2026-12-14 was
`a30655f45f4a7b4f9dba2d6b51d78733be33687eae3e8b9795e2234d54ef4e56`.

Run `./probes/mtg_jamendo_probe.ps1` from PowerShell with internet access on your own computer. The source on the upstream branch may change.

| Check | Tracks |
| --- | ---: |
| Unique track IDs | 55,609 |
| At least one mood/theme tag | 18,486 |
| Piano and duration ≥ 90 s | 6,978 |
| Of those, no mood/theme tag | 3,828 |
| Of the 6,978, explicitly tagged relaxing | 320 |
| Of the 320, also tagged classical | 174 |

**Parsing check.** The header has six fields. The rows have 6 to 39 fields because each tag occupies its own tab-separated field. Reading only the sixth field finds just 153 tracks with mood/theme tags. Reading every field after duration reproduces the published count of 18,486. In Spark, read each line as text, split on tabs and keep the entire tag array.

**Decision for a first baseline.** Filter on piano and duration. Rank known relaxing matches first. Preserve missing labels as unknown. The catalog does not establish that piano is present throughout the song, that a recording has no vocals, or that a track can be licensed for a particular use.

**What remains untested.** These counts measure coverage. To test recommendation quality, compare a tag-based baseline with semantic or hybrid retrieval on the same held-out briefs. Use human relevance judgments for the top five results, and separately count hard-constraint violations and unsupported claims. Keep the simpler approach if the more complex one adds no measurable benefit.

## Rock and alternative query counts

Using the already downloaded metadata, the exact tags are `genre---rock`, `genre---alternative`, and `genre---alternativerock`. Counts below are distinct track IDs and distinct artist IDs, with no duration filter.

| Exact tag condition (all tags required) | Tracks | Artists |
| --- | ---: | ---: |
| Piano + rock | 347 | 131 |
| Piano + alternative | 199 | 72 |
| Piano + rock + alternative | 37 | 26 |
| Piano + alternativerock | 5 | 4 |
| Piano with either alternativerock or both rock and alternative | 41 | 29 |
| Overlap: piano+alternativerock and piano+rock+alternative | 1 | 1 |

Reproduce in PowerShell using a previously downloaded copy. Set `$path` to the metadata file if it is stored elsewhere.

```powershell
$path = Get-ChildItem -LiteralPath $env:TEMP -Filter 'mtg-jamendo-autotagging*.tsv' |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
if (-not $path) { throw 'Run the metadata probe first.' }
$rows = foreach ($line in (Get-Content $path | Select-Object -Skip 1)) {
  $f = $line -split "`t"
  [pscustomobject]@{
    Track = $f[0]; Artist = $f[1]
    Tags = @($f[5..($f.Length - 1)] | Where-Object { $_ })
  }
}
$conditions = [ordered]@{
  'piano + rock' = @('instrument---piano','genre---rock')
  'piano + alternative' = @('instrument---piano','genre---alternative')
  'piano + rock + alternative' = @('instrument---piano','genre---rock','genre---alternative')
  'piano + alternativerock' = @('instrument---piano','genre---alternativerock')
}
$sets = @{}
foreach ($name in $conditions.Keys) {
  $need = $conditions[$name]
  $sets[$name] = @($rows | Where-Object {
    $row = $_
    @($need | Where-Object { $row.Tags -notcontains $_ }).Count -eq 0
  })
  $m = $sets[$name]
  "{0}: tracks={1}, artists={2}" -f $name,
    @($m.Track | Sort-Object -Unique).Count,
    @($m.Artist | Sort-Object -Unique).Count
}
$union = @(($sets['piano + rock + alternative'] + $sets['piano + alternativerock']) | Sort-Object Track -Unique)
$overlap = @($sets['piano + alternativerock'] | Where-Object { $sets['piano + rock + alternative'].Track -contains $_.Track })
"union: tracks={0}, artists={1}" -f @($union.Track | Sort-Object -Unique).Count, @($union.Artist | Sort-Object -Unique).Count
"overlap: tracks={0}, artists={1}" -f @($overlap.Track | Sort-Object -Unique).Count, @($overlap.Artist | Sort-Object -Unique).Count
```
