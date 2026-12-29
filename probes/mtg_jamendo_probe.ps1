# Small feasibility probe for MTG-Jamendo public autotagging metadata.
# The raw autotagging.tsv path points to raw_30s_cleantags_50artists.tsv.
# Only metadata is downloaded; it is stored in the system temp directory.
$ErrorActionPreference = 'Stop'
$source = 'https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/raw_30s_cleantags_50artists.tsv'
$path = Join-Path $env:TEMP ('mtg-jamendo-autotagging-' + [guid]::NewGuid().ToString('N') + '.tsv')
Invoke-WebRequest -Uri $source -OutFile $path
$lines = Get-Content -Path $path
$rows = foreach ($line in ($lines | Select-Object -Skip 1)) {
  $fields = $line -split "`t"
  [pscustomobject]@{
    Duration = [double]$fields[4]
    Tags = @($fields[5..($fields.Length - 1)] | Where-Object { $_ })
  }
}
$withMood = @($rows | Where-Object { @($_.Tags | Where-Object { $_ -like 'mood/theme---*' }).Count -gt 0 })
$piano = @($rows | Where-Object { $_.Tags -contains 'instrument---piano' })
$piano90 = @($piano | Where-Object { $_.Duration -ge 90 })
$piano90MissingMood = @($piano90 | Where-Object { @($_.Tags | Where-Object { $_ -like 'mood/theme---*' }).Count -eq 0 })
$pianoRelaxing = @($piano | Where-Object { $_.Tags -contains 'mood/theme---relaxing' })
$pianoRelaxing90 = @($pianoRelaxing | Where-Object { $_.Duration -ge 90 })
$pianoRelaxing90Classical = @($pianoRelaxing90 | Where-Object { $_.Tags -contains 'genre---classical' })
$similarMoods = @('mood/theme---relaxing', 'mood/theme---meditative', 'mood/theme---dream')
$pianoSimilarMood = @($piano | Where-Object { @($_.Tags | Where-Object { $_ -in $similarMoods }).Count -gt 0 })
$pianoSimilarMood90 = @($pianoSimilarMood | Where-Object { $_.Duration -ge 90 })
[pscustomobject]@{
  Rows = $rows.Count
  MissingMoodLabel = $rows.Count - $withMood.Count
  PianoTag = $piano.Count
  PianoAtLeast90Seconds = $piano90.Count
  PianoAtLeast90MissingMood = $piano90MissingMood.Count
  PianoAndRelaxing = $pianoRelaxing.Count
  PianoAndRelaxingAtLeast90Seconds = $pianoRelaxing90.Count
  PianoRelaxingAtLeast90AndClassical = $pianoRelaxing90Classical.Count
  PianoAndRelaxingOrMeditativeOrDream = $pianoSimilarMood.Count
  PianoAndSimilarMoodAtLeast90Seconds = $pianoSimilarMood90.Count
} | Format-List
# Remove-Item -LiteralPath $path  # Uncomment to remove the temp copy after reviewing output.
