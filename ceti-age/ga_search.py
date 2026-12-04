"""GA-only CeTI-Age search with the same sequence evaluator as ESNAS."""

from time import perf_counter

from search import CetiAgeESNAS
from src.algorithms.ESN_GA import ESN_GA


class CetiAgeGA(ESN_GA):
    """Run the repository GA on complete segments and track batch progress."""

    def __init__(self, *args, frames=20, warmup=3, seed=1234123123, **kwargs):
        super().__init__(*args, **kwargs)
        self.frames = frames
        self.warmup = warmup
        self.run_seed = seed
        self.search_started = None
        self.search_progress = []

    def evaluateArchitecture(self, individual):
        # Use the exact fitting, seed, and segment-level metric path used by
        # ESNAS; only the architecture search algorithm differs.
        return CetiAgeESNAS.evaluateArchitecture(self, individual)

    def evaluateParallel(self, population):
        if self.search_started is None:
            self.search_started = perf_counter()
        result = super().evaluateParallel(population)
        if self.fitnesses:
            self.bestFitness = min(self.fitnesses, key=lambda errors: errors[0])
        self.search_progress.append({
            "elapsed_search_seconds": perf_counter() - self.search_started,
            "scheduled_fit_slots_so_far": len(self.fitnesses) * self.evalParams.numEvals,
            "best_mean_validation_macro_f1_so_far": 1.0 - self.bestFitness[0],
            "architectures_in_batch": len(population),
        })
        return result
