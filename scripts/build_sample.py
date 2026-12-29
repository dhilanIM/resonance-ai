#!/usr/bin/env python3
"""Build a small piano/rock sample from MTG-Jamendo TSV metadata."""

import argparse
import csv
from pathlib import Path

EXPECTED_TRACKS = 41
EXPECTED_ARTISTS = 29
CATEGORIES = {
    "genres": "genre---",
    "instruments": "instrument---",
    "moods": "mood/theme---",
}
FIELDS = ["track_id", "artist_id", "duration_s", "genres", "instruments", "moods"]


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to the local autotagging TSV")
    parser.add_argument(
        "-o", "--output", type=Path,
        default=repo_root / "data" / "piano_rock.csv",
        help="Output CSV path (default: data/piano_rock.csv)",
    )
    args = parser.parse_args()

    selected = []
    with args.input.open("r", encoding="utf-8", newline="") as source:
        reader = csv.reader(source, delimiter="\t")
        next(reader, None)  # Header
        for fields in reader:
            if len(fields) < 6:
                continue
            track_id, artist_id = fields[0], fields[1]
            duration = float(fields[4])
            tags = [tag for tag in fields[5:] if tag]
            tag_set = set(tags)
            matches = (
                "instrument---piano" in tag_set
                and (
                    "genre---alternativerock" in tag_set
                    or {"genre---alternative", "genre---rock"}.issubset(tag_set)
                )
            )
            if not matches:
                continue

            row = {
                "track_id": track_id,
                "artist_id": artist_id,
                "duration_s": format(duration, ".15g"),
            }
            for column, prefix in CATEGORIES.items():
                values = sorted({tag[len(prefix):] for tag in tags if tag.startswith(prefix)})
                row[column] = "|".join(values)
            selected.append(row)

    selected.sort(key=lambda row: row["track_id"])
    track_count = len({row["track_id"] for row in selected})
    artist_count = len({row["artist_id"] for row in selected})
    if len(selected) != track_count:
        raise ValueError(f"Expected unique tracks, found duplicate IDs in {len(selected)} rows")
    if track_count != EXPECTED_TRACKS or artist_count != EXPECTED_ARTISTS:
        raise ValueError(
            f"Expected {EXPECTED_TRACKS} tracks and {EXPECTED_ARTISTS} artists; "
            f"found {track_count} tracks and {artist_count} artists"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    print(f"Wrote {track_count} tracks from {artist_count} artists to {args.output}")


if __name__ == "__main__":
    main()
