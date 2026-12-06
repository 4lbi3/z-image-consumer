"""Several images through one stream of weights: the zig-zag block schedule.

When the weights come from the disk, a transformer step costs the time to read the
blocks that are not on the GPU, whatever the image does with them. FlexGen (Sheng et
al., ICML 2023) runs a block for every sequence of a batch before moving to the
next block, so each block's weights are loaded once for all of them. Here the same
order runs *images*, one after the other, never batched: within every denoising
step, block k runs for image 1, then image 2, ..., then block k+1 for image 1.
Every image computes exactly what it computes alone (the same modules, kernels,
shapes and inputs), so in the exact mode each image of a group is bit for bit the
image made alone.

The pipeline and the models are diffusers' and transformers', unmodified. Each
image runs the whole ``ZImagePipeline`` call in its own thread; the threads hand a
*baton* to each other, so exactly one of them runs at any time, and they pass it
at the start of every streamed module (the runtime's forward pre-hooks). The CUDA
work of all of them goes to the same default stream in the order they issue it.

``Baton.pass_turn``: let every other image run up to the same point, then go on.
``Baton.barrier``: wait until every image still running has reached the same
point (the end of the transformer before the first decode; the text encoder,
which only the images whose prompt is not cached yet enter); the images then go
on one by one, in their order.

A failure in one image (an exception, a cancel) stops all of them: the others
raise ``Aborted`` at their next pass, and ``run`` raises the first error.
"""

import threading

_local = threading.local()


def current():
    """The group worker that runs on this thread, or None outside a group."""
    return getattr(_local, "worker", None)


class Aborted(Exception):
    """Another image of the group failed: this one stops too."""


class Worker:
    def __init__(self, baton, index, tag):
        self.baton = baton
        self.index = index
        self.tag = tag  # the caller's name for this image (a job index, a prompt)

    def pass_turn(self):
        self.baton.pass_turn(self.index)

    def barrier(self, name):
        return self.baton.barrier(self.index, name)


class Baton:
    """Turns among ``count`` threads: one runs, the others wait (see the module)."""

    def __init__(self, count):
        self.count = count
        self.condition = threading.Condition()
        self.turn = 0
        self.alive = [True] * count
        self.arrived = {}  # barrier name -> indices waiting there
        self.released = {}  # barrier name -> {"participants": [...], "left": {...}}
        self.error = None
        self.passes = 0  # turns handed over, for the tests

    def _next(self, index):
        for step in range(1, self.count + 1):
            other = (index + step) % self.count
            if self.alive[other]:
                return other
        return index

    def _wait(self, index):
        while self.turn != index and self.error is None:
            self.condition.wait()
        if self.error is not None:
            raise Aborted("another image of the group failed")

    def start(self, index):
        with self.condition:
            self._wait(index)

    def pass_turn(self, index):
        with self.condition:
            if self.error is not None:
                raise Aborted("another image of the group failed")
            following = self._next(index)
            if following != index:
                self.passes += 1
                self.turn = following
                self.condition.notify_all()
            self._wait(index)

    def barrier(self, index, name):
        """Wait here until every image still running is here too; returns the indices
        of those that came, in order. They go on one at a time from the first."""
        with self.condition:
            self.arrived.setdefault(name, set()).add(index)
            while True:
                if self.error is not None:
                    raise Aborted("another image of the group failed")
                group = self.released.get(name)
                if group is not None and index in group["left"] and self.turn == index:
                    group["left"].discard(index)
                    if not group["left"]:
                        del self.released[name]
                    return group["participants"]
                arrived = self.arrived.get(name, set())
                if group is None and all(i in arrived or not self.alive[i] for i in range(self.count)):
                    participants = sorted(arrived)
                    del self.arrived[name]
                    self.released[name] = {"participants": participants, "left": set(participants)}
                    self.turn = participants[0]
                    self.condition.notify_all()
                    continue
                if self.turn == index:
                    self.turn = self._next(index)
                    self.condition.notify_all()
                self._wait_any(index)

    def _wait_any(self, index):
        # In a barrier a thread may be woken for its turn only to hand it on.
        while self.turn != index and self.error is None:
            self.condition.wait()

    def finish(self, index, error=None):
        with self.condition:
            self.alive[index] = False
            if error is not None and self.error is None and not isinstance(error, Aborted):
                self.error = error
            if self.turn == index:
                self.turn = self._next(index)
            self.condition.notify_all()


def run(jobs, tags=None, wrap=None):
    """Run ``jobs`` (callables without arguments), each in its own thread, under one
    baton; returns their results in order. ``tags[i]`` is what ``current().tag`` gives
    in job i (default: i). ``wrap`` is a context manager factory entered in each
    thread around its job (thread-local modes such as ``torch.inference_mode``).
    Raises the first error of a job; the other jobs stop at their next pass."""
    count = len(jobs)
    tags = list(range(count)) if tags is None else list(tags)
    baton = Baton(count)
    results = [None] * count

    def body(index):
        _local.worker = Worker(baton, index, tags[index])
        error = None
        try:
            baton.start(index)
            if wrap is None:
                results[index] = jobs[index]()
            else:
                with wrap():
                    results[index] = jobs[index]()
        except BaseException as caught:  # surfaced by run, after every thread ended
            error = caught
        finally:
            _local.worker = None
            baton.finish(index, error)

    threads = [threading.Thread(target=body, args=(i,), name=f"image-{i}", daemon=True) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if baton.error is not None:
        raise baton.error
    return results
