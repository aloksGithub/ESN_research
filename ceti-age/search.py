"""CeTI-Age evaluator for the repository's ESNAS search."""

import copy
from time import perf_counter

import numpy as np
import reservoirpy as rpy

from ceti.models import construct_sequence_model, fit_sequences
from ceti.search import CetiESNAS
from metrics import predict_scores


class CetiAgeESNAS(CetiESNAS):
    """Keep ESNAS's GA/BO loop with segment-aware model fitting."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.search_started = None
        self.search_progress = []

    def evaluateParallel(self, population):
        if self.search_started is None:
            self.search_started = perf_counter()
        result = super().evaluateParallel(population)
        self.search_progress.append({
            "elapsed_search_seconds": perf_counter() - self.search_started,
            "scheduled_fit_slots_so_far": len(self.fitnesses) * self.evalParams.numEvals,
            "best_mean_validation_macro_f1_so_far": 1.0 - self.bestFitness[0],
            "architectures_in_batch": len(population),
        })
        return result

    def evaluateArchitecture(self, individual):
        data = self.experimentData
        train_x = list(data.trainX.reshape(-1, self.frames, data.trainX.shape[-1]))
        train_y = list(data.trainY.reshape(-1, self.frames, self.outputDim))
        val_x = data.valX.reshape(-1, self.frames, data.valX.shape[-1])
        attempts = []
        first_model = None
        for index in range(self.evalParams.numEvals):
            try:
                seed = self.run_seed + 1000 * index
                rpy.verbosity(0)
                rpy.set_seed(seed)
                np.random.seed(seed)
                model = construct_sequence_model(individual)
                fit_sequences(model, train_x, train_y, self.warmup, ridge_passes=1)
                if index == 0:
                    # Preserve the predetermined model before validation changes its state.
                    first_model = copy.deepcopy(model)
                scores = predict_scores(model, val_x, self.outputDim)
                errors = [metric(data.valY, scores) for metric in self.evalParams.errorMetrics]
                if not np.isfinite(errors).all():
                    raise ValueError("Non-finite validation metrics")
                attempts.append(errors)
            except Exception:
                return individual, list(self.evalParams.defaultErrors), None
        return individual, np.mean(attempts, axis=0).tolist(), first_model
