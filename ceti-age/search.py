"""Four-task CeTI-Age evaluator for the repository's ESNAS search."""

import copy

import numpy as np
import reservoirpy as rpy

from ceti.models import construct_sequence_model, fit_sequences
from ceti.search import CetiESNAS
from metrics import predict_scores


class CetiAgeESNAS(CetiESNAS):
    """Keep ESNAS's GA/BO loop, with four-class segment-aware model fitting."""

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
