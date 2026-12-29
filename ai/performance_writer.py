"""One background thread stores all performance reports, so slow storage never holds the measurement lock.

Work runs in the order it arrived. A newer snapshot replaces the waiting one from the same attempt. An outcome is
never replaced by a periodic snapshot. The queue is bounded and callers wait only for a limited time.

A bounded queue can lose work. Every task that is dropped or fails is counted and told to its owner, who may ask for
another look `later`, when the storage answers again.
"""
from collections import OrderedDict
from contextlib import contextmanager, suppress
import fcntl
import os
import threading
import time

LIMIT = 32          # waiting tasks, normally one or two
PHASE_WAIT = 0.5    # a new phase, once per slow period
FINAL_WAIT = 2.0    # an outcome, a settlement or a reconciliation
KNOWN = 256         # reports whose last stored position is remembered
LOCK_WAIT = 2.0     # the writer thread waits this long for another process that changes the reports
RETRY = 1, 5, 30, 60, 300, 300      # seconds between new looks after a loss, then the next job or restart takes over


class Busy(OSError):
    """The storage gave no answer in time. Nothing was changed."""


@contextmanager
def exclusive(folder):
    """One process at a time compares and changes the reports in the folder. The lock ends with its process."""
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        until = time.monotonic() + LOCK_WAIT
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    raise Busy('another process holds the reports') from None
                time.sleep(0.02)
        yield
    finally:
        os.close(fd)


class Task:
    __slots__ = ('key', 'run', 'sequence', 'keep', 'lost', 'done', 'ok', 'loss')

    def __init__(self, key, run, sequence, keep, lost=None):
        self.key, self.run, self.sequence, self.keep, self.lost = key, run, sequence, keep, lost
        self.done = threading.Event()
        self.ok = False         # the work was carried out. False without a loss: it was refused, or had nothing to do
        self.loss = ''          # why the work was never carried out: full, thread or the type of the error


class Writer:
    def __init__(self, limit=LIMIT):
        self.limit = limit
        self.wake = threading.Condition()
        self.waiting = OrderedDict()
        self.thread = None
        self.slow = False       # the last caller ran out of time, or the last task was slow
        self.dropped = 0        # tasks that found no room
        self.lost = 0           # kept tasks among those, and kept tasks that failed
        self.again = None       # another look at what was lost, True while something remains
        self.due, self.step = None, 0

    def submit(self, key, run, *, sequence=0, keep=False, lost=None):
        """`lost` is called with the reason, outside the lock, when the work was dropped or failed."""
        gone = []
        try:
            return self._submit(gone, key, run, sequence, keep, lost)
        finally:
            for task, reason in gone:
                self._lose(task, reason)

    def _submit(self, gone, key, run, sequence, keep, lost):
        with self.wake:
            old = self.waiting.get(key)
            if old:
                if old.keep and not keep or old.sequence > sequence:
                    return old
                old.run, old.sequence, old.keep, old.lost = run, sequence, keep, lost
                return old
            task = Task(key, run, sequence, keep, lost)
            if len(self.waiting) >= self.limit:
                self.dropped += 1
                victim = next((k for k, t in self.waiting.items() if not t.keep), None)
                if victim is None:
                    # Prefer to lose what its owner can settle afterwards.
                    victim = next((k for k, t in self.waiting.items() if t.lost), None)
                    if not keep or victim is None and lost:
                        gone.append((task, 'full'))
                        return task
                    victim = next(iter(self.waiting)) if victim is None else victim
                gone.append((self.waiting.pop(victim), 'full'))
            self.waiting[key] = task
            if self.thread is None or not self.thread.is_alive():
                thread = threading.Thread(target=self._work, name='performance-writer', daemon=True)
                try:
                    thread.start()
                except RuntimeError:            # no thread available; a later task tries again
                    del self.waiting[key]
                    gone.append((task, 'thread'))
                    return task
                self.thread = thread
            self.wake.notify()
            return task

    def _lose(self, task, reason):
        task.loss, task.run, lost, task.lost = reason, None, task.lost, None
        if task.keep:
            with self.wake:
                self.lost += 1
        if lost:
            with suppress(Exception):
                lost(reason)
        task.done.set()

    def later(self, look):
        """Something was lost. The writer thread calls `look` when it has nothing else to do, a limited number of times."""
        with self.wake:
            self.again, self.step = look, 0
            self.due = time.monotonic() + RETRY[0]
            self.wake.notify()

    def _look(self):
        with self.wake:
            look, self.due = self.again, None
        try:
            left = look()
        except Exception:
            left = True
        with self.wake:
            if self.due is None and left:       # a new loss meanwhile has already set its own time
                self.step += 1
                if self.step < len(RETRY):
                    self.due = time.monotonic() + RETRY[self.step]

    def wait(self, task, seconds, *, always=False):
        """True when the task has been handled, or lost, see `ok` and `loss`. During a slow period only `always` waits."""
        if threading.current_thread() is self.thread:
            return task.done.is_set()
        if self.slow and not always:
            return task.done.is_set()
        if task.done.wait(seconds):
            return True
        self.slow = True
        return False

    def _work(self):
        while True:
            with self.wake:
                while not self.waiting and (self.due is None or self.due > time.monotonic()):
                    self.wake.wait(None if self.due is None else max(0, self.due - time.monotonic()))
                task = self.waiting.popitem(last=False)[1] if self.waiting else None
            if task is None:
                self._look()
                continue
            started, error = time.monotonic(), None
            try:
                task.ok = bool(task.run())
            except Exception as problem:        # diagnostics never affect the job
                error = type(problem).__name__
            self.slow = time.monotonic() - started > PHASE_WAIT
            if error:
                self._lose(task, error)
            task.run = task.lost = None
            task.done.set()


class Positions:
    """What this process last stored per report. Used by the writer thread only."""
    def __init__(self):
        self.last = OrderedDict()

    def stale(self, path, generation, sequence, final):
        known = self.last.get(path)
        if not known or generation > known[0]:
            return False
        return generation < known[0] or sequence <= known[1] or known[2] and not final

    def first(self, path, generation):
        known = self.last.get(path)
        return not known or generation > known[0]

    def store(self, path, generation, sequence, final):
        self.last[path] = generation, sequence, final
        self.last.move_to_end(path)
        while len(self.last) > KNOWN:
            self.last.popitem(last=False)
