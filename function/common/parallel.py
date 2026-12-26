from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

IMAGE_THREADS = 8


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


def load_batches(load, n_images, batch_size):
    """Yields one iterator per batch over load(0), load(1), ... in order, with a per-image progress bar.
    Each iterator has to be used up before the next batch.

    Threads instead of DataLoader workers: on Windows every worker is a new process that imports the
    whole program again, which takes longer than loading the few thousand images of a val split.
    Only the current batch is loaded, so the images never have to fit in RAM together.
    """
    with ThreadPoolExecutor(max_workers=IMAGE_THREADS) as pool, tqdm(total=n_images, unit="img") as bar:
        def batch(indices):
            for item in pool.map(load, indices):
                yield item
                bar.update()

        for start in range(0, n_images, batch_size):
            yield batch(range(start, min(start + batch_size, n_images)))
