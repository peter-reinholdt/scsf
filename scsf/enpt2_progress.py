"""ENPT2 status reporting; observations never change the calculation."""
from threading import Event, Lock, Thread
from time import perf_counter


def format_seconds(seconds):
    seconds = max(0., float(seconds))
    if seconds < 60:
        return f'{seconds:.1f} s'
    minutes, seconds = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f'{minutes} min {seconds:02d} s'
    hours, minutes = divmod(minutes, 60)
    return f'{hours} h {minutes:02d} min'


def format_energies(values, errors=None):
    """One root as 'x ± s Eh'; several roots labelled by root index."""
    terms = []
    for i, value in enumerate(values):
        text = f'{value:.9f}' if errors is None else f'{value:.9f} ± {errors[i]:.2e}'
        terms.append(text if len(values) == 1 else f'root {i}: {text}')
    return ', '.join(terms)+' Eh'


class ProgressPrinter:
    """Human-readable stage messages and a read-only native-counter heartbeat.

    Stage messages are printed by the calculation thread. The heartbeat thread
    only polls the native atomic counters; its interval grows with the time
    spent in the pass (at most once a minute) to keep long runs readable.
    """
    def __init__(self, native_snapshot, interval=10.):
        self._native_snapshot = native_snapshot
        self._interval = interval
        self._stop = Event()
        self._lock = Lock()
        self._thread = None
        self._running = False
        self._started = perf_counter()

    def start(self):
        self._stop.clear()
        self._thread = Thread(target=self._heartbeat, name='scsf-enpt2-progress', daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    @staticmethod
    def _print(text):
        print(f'ENPT2 | {text}', flush=True)

    def __call__(self, event):
        with self._lock:
            handler = getattr(self, '_on_'+event['phase'], None)
            if handler is not None:
                handler(event)

    def _on_preparing(self, event):
        self._running, self._started = True, perf_counter()
        eps2 = event['eps2']
        what = 'exact PT2 (no screening)' if eps2 == 0 else f'couplings below eps2 = {eps2:.3g} Eh are skipped'
        self._print(f'deterministic pass over every external configuration; {what}')

    def _on_prepared(self, event):
        self._running = False
        seconds = event.get('pass_seconds')
        timing = f'{format_seconds(seconds)}, ' if seconds else ''
        self._print(f"  PT2(eps2) = {format_energies(event['corrections'])}  "
                    f"[{timing}{event['leaf_population']:,} leaves, {event['external_csfs']:.3g} external CSFs]")
        if 'extrapolated_corrections' in event:
            self._print(f"  extrapolated to eps2 -> 0 from {event['screening_levels']} screening levels: PT2 = "
                        f"{format_energies(event['extrapolated_corrections'], event['extrapolation_uncertainties'])}")

    def _heartbeat(self):
        while True:
            with self._lock:
                elapsed = perf_counter()-self._started
            if self._stop.wait(max(self._interval, min(60., .15*elapsed))):
                return
            # Only this private, lock-independent atomic getter runs off-thread.
            native = self._native_snapshot()
            with self._lock:
                if not self._running or not native.get('running'):
                    continue
                self._print(f"  ... {native['completed_leaves']:,}/{native['total_leaves']:,} leaves done, "
                            f"{native['external_csfs']:.3g} external CSFs so far, "
                            f"{format_seconds(perf_counter()-self._started)} elapsed")
