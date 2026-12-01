"""ENPT2 status reporting; observations never feed back into the sampling plan."""
from threading import Event, Lock, Thread
from time import perf_counter

_STAGE_NAMES = {
    'preparing': 'deterministic pass',
    'cutoff_probing': 'threshold probes',
    'rebaselining': 'deterministic pass (refined threshold)',
    'pilot_start': 'pilot sample',
    'terminal_start': 'sampling',
    'terminal_plan': 'sampling',
}
_STATUS = {
    'target_met': 'target met',
    'precision_miss': 'target NOT met',
    'complete': 'exact, every leaf evaluated',
    'unresolved_zero_variance': 'unresolved: zero sample variance in a stratum',
}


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
        text = f'{value:.9f}' if errors is None else f'{value:.9f} ± {errors[i]:.9f}'
        terms.append(text if len(values) == 1 else f'root {i}: {text}')
    return ', '.join(terms)+' Eh'


class ProgressPrinter:
    """Human-readable stage messages and a read-only native-counter heartbeat.

    Stage messages are printed by the calculation thread. The heartbeat thread
    only polls the native atomic counters; its interval grows with the time
    spent in a stage (at most once a minute) to keep long runs readable.
    """
    def __init__(self, native_snapshot, interval=10.):
        self._native_snapshot = native_snapshot
        self._interval = interval
        self._stop = Event()
        self._lock = Lock()
        self._thread = None
        self._latest = {}
        self._step = 0
        self._stage = None
        self._stage_started = self._created = perf_counter()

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

    def _begin(self, stage, text):
        self._step += 1
        self._stage = stage
        self._stage_started = perf_counter()
        self._print(f'Step {self._step}: {text}')

    def __call__(self, event):
        with self._lock:
            self._latest = dict(event, timestamp=perf_counter())
            phase = event['phase']
            handler = getattr(self, '_on_'+phase, None)
            if handler is not None:
                handler(event)
            elif phase.endswith('_progress'):
                self._on_progress(event)

    def _on_preparing(self, event):
        self._step = 0
        self._begin('preparing', f"deterministic pass, screening threshold eps2 = {event['eps2_deterministic']:.3g} Eh")
        self._print('  every external configuration; couplings below eps2 are skipped')

    def _on_prepared(self, event):
        seconds = event.get('pass_seconds')
        timing = f'{format_seconds(seconds)}, ' if seconds else ''
        self._print(f"  deterministic PT2 = {format_energies(event['deterministic_corrections'])}  "
                    f"[{timing}{event['leaf_population']:,} leaves, "
                    f"{event['deterministic_external_csfs']:.3g} external CSFs]")

    def _target(self, event):
        relative, absolute = event.get('relative_error'), event.get('absolute_error')
        target = relative if absolute is None else absolute
        if target is None or getattr(self, '_announced', None) == (relative, absolute):
            return
        self._announced = (relative, absolute)
        if target == 0:
            self._print('Target: exact PT2 (every leaf evaluated)')
        elif absolute is not None:
            self._print(f'Target: standard error {absolute:.3g} Eh for every root')
        else:
            self._print(f'Target: relative standard error {100*relative:.3g}% of PT2 for every root')

    def _on_pilot_start(self, event):
        self._target(event)
        remaining = event['leaf_population']-event['completed_fine_leaves']
        self._begin('pilot_start', f"pilot: exact PT2 for {event['selected_total']:,} random leaves "
                    f"(of {remaining:,} not yet exact) to estimate the remainder beyond the deterministic part")

    def _on_terminal_start(self, event):
        self._target(event)
        if event.get('selected_completed', 0):
            self._begin('terminal_start', f"resuming: {event['selected_completed']:,} of "
                        f"{event['selected_total']:,} planned leaves already evaluated")
        else:
            self._begin('terminal_start', f"exact PT2 for {event['selected_total']:,} leaves")

    def _on_progress(self, event):
        done, total = event.get('selected_completed', 0), event.get('selected_total', 0)
        if total and done >= total:
            return  # the stage summary (pilot estimate or result) follows directly
        text = f'  {done:,}/{total:,} leaves'
        if 'partial_corrections' in event:
            text += (f": PT2 ≈ {format_energies(event['partial_corrections'], event['partial_standard_errors'])}"
                     f" (running estimate)")
        self._print(text+f"  [{format_seconds(perf_counter()-self._stage_started)}]")

    def _on_pilot_complete(self, event):
        self._print(f"  pilot estimate: PT2 = {format_energies(event['corrections'], event['standard_errors'])}"
                    f"  [{format_seconds(perf_counter()-self._stage_started)}, "
                    f"{event.get('fine_external_csfs', 0):.3g} external CSFs]")

    def _on_cutoff_probing(self, event):
        self._begin('cutoff_probing', f"choosing the deterministic threshold: probing the "
                    f"{event['pilot_leaves']:,} pilot leaves at finer eps2")

    def _on_cutoff_choice(self, event):
        candidates, chosen = event['candidates'], event['chosen']
        if len(candidates) == 1:
            if self._stage != 'cutoff_probing':
                self._step += 1
                self._print(f"Step {self._step}: keeping eps2 = {chosen:.3g} Eh; predicted sampling "
                            f"({format_seconds(candidates[0]['sampling_seconds'])}) does not justify a finer pass")
            return
        self._print('    eps2 (Eh)   new pass    sampling    predicted')
        for c in candidates:
            mark = '  <- chosen' if c['eps'] == chosen else ''
            self._print(f"    {c['eps']:<10.3g} {format_seconds(c['pass_seconds']):>9} "
                        f"{format_seconds(c['sampling_seconds']):>11} "
                        f"{format_seconds(c['pass_seconds']+c['sampling_seconds']):>12}{mark}")

    def _on_rebaselining(self, event):
        self._stage = 'rebaselining'
        self._stage_started = perf_counter()
        self._print(f"  recomputing the deterministic pass at eps2 = {event['eps2_deterministic']:.3g} Eh")

    def _on_rebaselined(self, event):
        seconds = event.get('pass_seconds')
        timing = f'  [{format_seconds(seconds)}]' if seconds else ''
        self._print(f"  deterministic PT2 = {format_energies(event['deterministic_corrections'])}{timing}")

    def _on_terminal_plan(self, event):
        planning = event.get('planning') or {}
        counts, sizes = planning.get('terminal_counts', []), planning.get('terminal_populations', [])
        chosen, population = sum(counts), sum(sizes)
        if counts and chosen == population:
            text = (f'exact completion: evaluating all {population:,} remaining leaves '
                    f'(cheaper than sampling at this target)')
        else:
            text = (f'sampling: exact PT2 for {chosen:,} of {population:,} remaining leaves, '
                    f'stratified by deterministic magnitude')
        self._begin('terminal_plan', text)

    def _on_complete(self, event):
        values, errors = event['corrections'], event['standard_errors']
        status = _STATUS.get(event['precision_status'], event['precision_status'])
        self._print(f"Result: PT2 = {format_energies(values, errors)}")
        baseline = event.get('baseline_corrections')
        if baseline is not None:
            remainder = [v-b for v, b in zip(values, baseline)]
            self._print(f"  = deterministic {format_energies(baseline)} + sampled remainder {format_energies(remainder)}")
        target, ratios = event.get('relative_error'), event.get('relative_standard_errors')
        absolute = event.get('absolute_error')
        if absolute:
            achieved = ', '.join(f'{e:.3g}' for e in errors)
            self._print(f"  standard error {achieved} Eh (target {absolute:.3g} Eh): {status}")
        elif target and ratios is not None:
            achieved = ', '.join(f'{100*r:.3g}%' for r in ratios)
            self._print(f"  relative standard error {achieved} (target {100*target:.3g}%): {status}")
        else:
            self._print(f'  {status}')
        self._print(f"  ENPT2 time {format_seconds(perf_counter()-self._created)}; "
                    f"{event.get('fine_external_csfs', 0):.3g} external CSFs evaluated exactly")

    def _heartbeat(self):
        while True:
            with self._lock:
                elapsed = perf_counter()-self._stage_started
            if self._stop.wait(max(self._interval, min(60., .15*elapsed))):
                return
            # Only this private, lock-independent atomic getter runs off-thread.
            # User callbacks are always called by the main calculation thread.
            native = self._native_snapshot()
            with self._lock:
                event = self._latest
                if not event or not native.get('running'):
                    continue
                name = _STAGE_NAMES.get(self._stage, 'working')
                leaves = f"{native['completed_leaves']:,}/{native['total_leaves']:,} leaves"
                if self._stage in ('pilot_start', 'terminal_start', 'terminal_plan') and event.get('selected_total'):
                    done = event.get('selected_completed', 0)+native['completed_leaves']
                    leaves = f"{done:,}/{event['selected_total']:,} leaves"
                self._print(f"  ... {name}: {leaves} done, {native['external_csfs']:.3g} external CSFs so far "
                            f"in this batch, {format_seconds(perf_counter()-self._stage_started)} in this step")
