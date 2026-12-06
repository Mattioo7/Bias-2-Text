from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm


def map_threads(fn, items, workers=1, desc=None):
    """fn applied to every item, results in input order, with a progress bar.

    Uses threads, so it only speeds up work that waits on I/O, such as API calls. workers=1 runs
    the items one after another in this thread. An exception in fn is raised here, after the
    calls already started have finished.
    """
    items = list(items)
    if workers <= 1:
        return [fn(item) for item in tqdm(items, desc=desc)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(tqdm(pool.map(fn, items), total=len(items), desc=desc))
