"""Balance a team-by-opponent battle grid across workers in stable order."""


def assignments(teams: int, opponents: int, workers: int) -> list[list[tuple[int, list[int]]]]:
    """Partition the row-major grid into balanced contiguous worker intervals.

    Each team has at most one fragment per worker. Splits occur only at worker
    boundaries, with no artificial chunk limit. Flattening worker entries
    preserves team order and opponent order, including repeated input teams.
    """
    if teams < 0 or opponents < 0 or workers < 1:
        raise ValueError("Counts must be nonnegative and workers must be positive")
    jobs: list[list[tuple[int, list[int]]]] = [[] for _ in range(workers)]
    quotient, remainder = divmod(teams * opponents, workers)
    position = 0
    for worker, entries in enumerate(jobs):
        stop = position + quotient + (worker < remainder)
        while position < stop:
            team, start = divmod(position, opponents)
            length = min(stop - position, opponents - start)
            entries.append((team, list(range(start, start + length))))
            position += length
    return jobs
