"""Deterministic crossword grid placement: backtracking, no model calls.

place(words) fits every word into a 9x9 grid so that:
- every word crosses at least one other (all words connected),
- crossing letters match,
- no accidental extra word-runs appear (the checker derives words from
  the grid itself, so two words sitting side by side would create runs
  that are not in the word list and fail),
- numbering/ids/row/col match check_puzzle.py exactly (1-based row/col).

Returns (grid, placements), or None when no layout was found within the
search budget — that is "not found", not proof the words cannot fit (the
same set can fit under another seed). The caller (creator) retries other
seeds/subsets first and treats policy relaxations as a last resort, so
the improvement log never blames a relaxation on search luck. A seed
shuffles placement choices so different runs produce different layouts
from the same words; the same seed always gives the same result.
"""
import random
import re

SIZE = 9
ATTEMPTS = 1000     # random word orders tried
MAX_NODES = 100    # backtracking budget per attempt


def place(words, seed=0, attempts=ATTEMPTS, max_nodes=MAX_NODES):
    """Fit exactly 8 `words` (unique, A-Z, length 3-9) into the grid.

    placements: [{id, direction, row, col, answer}] in checker format.
    attempts/max_nodes expose the search budget. Measured warning: success
    is back-loaded (attempts=50 finds ~1/5 of fittable sets, full budget
    ~8/10 on the sample set), so cheap screening rejects most good
    subsets; budget ~2s per subset at full attempts instead.
    """
    try:
        words = list(words)
    except TypeError:
        raise ValueError(f"words must be a list of 8 words, got {words!r}")
    if len(words) != 8:
        raise ValueError(f"need exactly 8 words, got {len(words)}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an int, got {seed!r}")
    for name, budget in (("attempts", attempts), ("max_nodes", max_nodes)):
        if not isinstance(budget, int) or isinstance(budget, bool) \
                or budget < 1:
            raise ValueError(f"{name} must be a positive int, got {budget!r}")
    for word in words:
        if not isinstance(word, str) or not re.fullmatch(r"[A-Z]{3,9}", word):
            raise ValueError(f"not a placeable word: {word!r}")
    if len(set(words)) != len(words):
        raise ValueError("words must be unique")

    rng = random.Random(seed)
    cells, placed, cell_dirs = {}, {}, {}
    cells_by_letter = {}  # letter -> set of cells, for candidates()
    first_options = None  # cached options for the (fixed) first word

    def fits(word, row, col, direction):
        dr, dc = (0, 1) if direction == "across" else (1, 0)
        end_row, end_col = row + dr * (len(word) - 1), col + dc * (len(word) - 1)
        if not (0 <= row < SIZE and 0 <= col < SIZE
                and 0 <= end_row < SIZE and 0 <= end_col < SIZE):
            return -1
        if (row - dr, col - dc) in cells or (end_row + dr, end_col + dc) in cells:
            return -1
        crossings = 0
        for i, letter in enumerate(word):
            r, c = row + dr * i, col + dc * i
            existing = cells.get((r, c))
            if existing is not None:
                # Same-direction overlap would merge two words into one
                # longer run the checker reads as a different word.
                if existing != letter or direction in cell_dirs[(r, c)]:
                    return -1
                crossings += 1
            elif (r + dc, c + dr) in cells or (r - dc, c - dr) in cells:
                return -1
        return crossings if crossings > 0 or not placed else -1

    def candidates(word):
        if not placed:
            nonlocal first_options
            if first_options is None:
                first_options = [
                    (0, (row, col, direction))
                    for direction in ("across", "down")
                    for row in range(SIZE)
                    for col in range(SIZE)
                    if fits(word, row, col, direction) >= 0
                ]
            options = list(first_options)
        else:
            positions = set()
            for i, letter in enumerate(word):
                for r, c in cells_by_letter.get(letter, ()):
                    positions.add((r, c, i))
            options = []
            for r, c, i in positions:
                for direction in ("across", "down"):
                    dr, dc = (0, 1) if direction == "across" else (1, 0)
                    row, col = r - dr * i, c - dc * i
                    crossings = fits(word, row, col, direction)
                    if crossings >= 0:
                        options.append((crossings, (row, col, direction)))
            options = list(dict.fromkeys(options))
        rng.shuffle(options)
        options.sort(key=lambda entry: -entry[0])
        return options

    def spanning_order():
        """Random order where each word shares a letter with an earlier
        word, so every word can cross the grid built so far. A single
        fixed order prunes valid layouts (a word may only connect via a
        word placed later), so place() retries many orders."""
        remaining = list(words)
        first = max(remaining, key=len)
        order = [first]
        remaining.remove(first)
        while remaining:
            seen_letters = set("".join(order))
            connected = [w for w in remaining if set(w) & seen_letters]
            if not connected:
                return None  # no shared letters: can never connect
            word = rng.choice(connected)
            order.append(word)
            remaining.remove(word)
        return order

    def search(order, index, nodes):
        if index == len(order):
            return True
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return False
        word = order[index]
        for crossings, (row, col, direction) in candidates(word):
            dr, dc = (0, 1) if direction == "across" else (1, 0)
            added = []
            for i, letter in enumerate(word):
                cell = (row + dr * i, col + dc * i)
                if cell not in cells:
                    cells[cell] = letter
                    cells_by_letter.setdefault(letter, set()).add(cell)
                    added.append(cell)
                cell_dirs.setdefault(cell, set()).add(direction)
            placed[word] = (row, col, direction)
            if search(order, index + 1, nodes):
                return True
            del placed[word]
            for i in range(len(word)):
                cell = (row + dr * i, col + dc * i)
                cell_dirs[cell].discard(direction)
            for cell in added:
                cells_by_letter[cells[cell]].discard(cell)
                del cells[cell]
        return False

    for _ in range(attempts):
        order = spanning_order()
        if order is None:
            return None
        cells.clear()
        placed.clear()
        cell_dirs.clear()
        cells_by_letter.clear()
        if search(order, 0, [0]):
            break
    else:
        return None
    grid = [
        "".join(cells.get((r, c), "#") for c in range(SIZE))
        for r in range(SIZE)
    ]
    return grid, _placements(grid, placed)


def _placements(grid, placed):
    """Numbering identical to check_puzzle.py: scan row-major, a cell
    that starts an across and/or down run takes the next number."""
    def at(r, c):
        return grid[r][c] if 0 <= r < SIZE and 0 <= c < SIZE else "#"

    by_start = {}
    for word, (row, col, direction) in placed.items():
        by_start[(row, col, direction)] = word
    placements, number = [], 0
    for r in range(SIZE):
        for c in range(SIZE):
            if at(r, c) == "#":
                continue
            starts = []
            for direction, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                if at(r - dr, c - dc) == "#" and at(r + dr, c + dc) != "#":
                    starts.append(direction)
            if starts:
                number += 1
                for direction in starts:
                    placements.append({
                        "id": f"{number}{direction[0].upper()}",
                        "direction": direction,
                        "row": r + 1,
                        "col": c + 1,
                        "answer": by_start[(r, c, direction)],
                    })
    return placements
