"""ENPT2 status reporting; observations never feed back into the sampling plan."""
from threading import Event, Lock, Thread
from time import perf_counter


class ProgressPrinter:
    """Main-thread stage messages and a read-only native-counter heartbeat."""
    def __init__(self, native_snapshot, interval=5.):
        self._native_snapshot = native_snapshot
        self._interval = interval
        self._stop = Event()
        self._lock = Lock()
        self._thread = None
        self._latest = {}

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
    def _values(values):
        return '['+', '.join(f'{x:.9g}' for x in values)+']'

    def __call__(self, event):
        with self._lock:
            self._latest = dict(event, timestamp=perf_counter())
            phase = event['phase']
            prefix = f"ENPT2 {phase}:"
            if phase == 'preparing':
                text = f"eps2_deterministic={event['eps2_deterministic']:.6g}; building context and deterministic profile"
            elif phase == 'prepared':
                text = (f"deterministic PT2={self._values(event['deterministic_corrections'])} Eh; "
                        f"screened external CSFs visited={event['deterministic_external_csfs']:,}; "
                        f"leaves={event['leaf_population']:,}")
            elif phase == 'rebaselined':
                text = (f"deterministic cutoff refined to eps2_deterministic={event['eps2_deterministic']:.6g}; "
                        f"deterministic PT2={self._values(event['deterministic_corrections'])} Eh")
            elif phase in ('pilot_complete', 'complete'):
                label = 'diagnostic pilot estimate' if phase == 'pilot_complete' else event['precision_status']
                text = (f"{label}; PT2={self._values(event['corrections'])} Eh; "
                        f"sigma={self._values(event['standard_errors'])} Eh; "
                        f"fine external CSFs visited={event.get('fine_external_csfs', 0):,}")
                summary = event.get('fine_external_csfs_per_leaf_summary')
                if summary:
                    text += (f"; CSFs per counted leaf min/median/max="
                             f"{summary['min']:,}/{summary['median']:,.0f}/{summary['max']:,}")
                if event.get('unknown_fine_leaf_counts', 0):
                    text += f"; uncounted leaves={event['unknown_fine_leaf_counts']:,}"
            else:
                text = (f"selected leaves completed={event.get('selected_completed', 0):,}/"
                        f"{event.get('selected_total', 0):,}; "
                        f"fine external CSFs visited={event.get('fine_external_csfs', 0):,}; "
                        f"completed fine contribution (partial)={self._values(event.get('completed_fine_corrections', []))} Eh")
            print(prefix, text, flush=True)

    def _heartbeat(self):
        while not self._stop.wait(self._interval):
            # Only this private, lock-independent atomic getter runs off-thread.
            # User callbacks are always called by the main calculation thread.
            native = self._native_snapshot()
            with self._lock:
                event = self._latest
                if not event:
                    continue
                elapsed = event.get('elapsed_seconds', 0.)+perf_counter()-event['timestamp']
                work = (f"; native batch leaves={native['completed_leaves']:,}/{native['total_leaves']:,}"
                        f"; batch external CSFs visited={native['external_csfs']:,}"
                        if native.get('running') else '')
                print(f"ENPT2 {event['phase']}: working, elapsed={elapsed:.1f} s{work}", flush=True)
