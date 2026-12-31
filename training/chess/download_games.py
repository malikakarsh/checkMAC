"""Stream rated games from the Lichess open database and save them as UCI moves.

Run: python training/chess/download_games.py --month 2026-11 --games 250000

Each line of data/lichess/games_<month>.tsv is one game:
white rating, black rating, result, moves (tab-separated; moves are space-separated).
"""
import argparse
import io
import re
import time
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import chess
import zstandard

DATA_DIR = Path(__file__).parents[2] / "data" / "lichess"
URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{}.pgn.zst"
MIN_PLIES = 10      # WHY: shorter games are mostly abandoned or accidental
MAX_RETRIES = 5

COMMENT = re.compile(r"\{[^}]*\}")
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


class HttpStream(io.RawIOBase):
    """Sequential HTTP reader that resumes from the last byte after a dropped connection."""

    def __init__(self, url):
        self.url, self.position, self.response = url, 0, None
        self.size = None

    def readable(self):
        return True

    def _open(self):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-"})
        self.response = urllib.request.urlopen(request, timeout=60)
        if self.size is None:
            self.size = self.position + int(self.response.headers["Content-Length"])

    def readinto(self, buffer):
        for attempt in range(MAX_RETRIES):
            try:
                if self.response is None:
                    self._open()
                n = self.response.readinto(buffer)
                # WHY: a dropped connection can look like a normal end of file
                if n == 0 and self.position < self.size:
                    raise OSError("connection closed early")
                self.position += n
                return n
            except OSError:
                self.response = None
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2 ** attempt)


def read_games(lines):
    """Yield (headers, movetext) for each game in a PGN line stream."""
    headers = {}
    for line in lines:
        if line.startswith("["):
            key, _, value = line[1:].partition(" ")
            headers[key] = value.strip()[1:-2]
        elif line.strip():
            yield headers, line
            headers = {}


def is_wanted(headers, min_rating):
    white, black = headers.get("WhiteElo", ""), headers.get("BlackElo", "")
    return (white.isdigit() and black.isdigit()
            and min(int(white), int(black)) >= min_rating
            and "Bullet" not in headers.get("Event", "")    # WHY: very fast games contain more blunders
            and headers.get("Termination") in ("Normal", "Time forfeit"))


def convert_game(game):
    """Convert PGN movetext to a TSV line of UCI moves, or None if it is too short or invalid."""
    white, black, result, movetext = game
    board, moves = chess.Board(), []
    try:
        for word in COMMENT.sub("", movetext).split():
            if word[0].isdigit() or word in RESULTS:
                continue
            moves.append(board.push_san(word.rstrip("?!")).uci())
    except ValueError:
        return None
    if len(moves) < MIN_PLIES:
        return None
    return f"{white}\t{black}\t{result}\t{' '.join(moves)}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--month", default="2026-11")
    parser.add_argument("--games", type=int, default=250_000)
    parser.add_argument("--min-rating", type=int, default=1800)
    parser.add_argument("--workers", type=int, default=2)   # WHY: the download is the bottleneck
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output = DATA_DIR / f"games_{args.month}.tsv"

    scanned = 0
    stream = HttpStream(URL.format(args.month))
    reader = zstandard.ZstdDecompressor().stream_reader(stream, read_size=1 << 20, read_across_frames=True)
    lines = io.TextIOWrapper(io.BufferedReader(reader, 1 << 20), encoding="utf-8")

    def wanted_batches(size=5000):
        # WHY: explicit batches keep the pool from reading the stream far ahead of the workers
        nonlocal scanned
        batch = []
        for headers, movetext in read_games(lines):
            scanned += 1
            if is_wanted(headers, args.min_rating):
                batch.append((headers["WhiteElo"], headers["BlackElo"], headers["Result"], movetext))
                if len(batch) == size:
                    yield batch
                    batch = []
        yield batch

    saved = failed = 0
    start = time.time()
    with Pool(args.workers) as pool, open(output, "w") as out:
        for batch in wanted_batches():
            for line in pool.map(convert_game, batch, chunksize=100):
                if line is None:
                    failed += 1
                elif saved < args.games:
                    out.write(line)
                    saved += 1
            print(f"scanned {scanned:,}  saved {saved:,}  skipped {failed:,}  "
                  f"downloaded {stream.position / 1e9:.2f} GB  {time.time() - start:.0f} s", flush=True)
            if saved >= args.games:
                break


if __name__ == "__main__":
    main()
