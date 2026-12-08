"""Predeclared common validation-driven learning-rate and stopping controller."""
from dataclasses import asdict, dataclass
import math


@dataclass
class PlateauEarlyStopController:
    minimum_epochs: int = 100
    patience_checks: int = 8
    progress_delta_hu: float = .1
    lr_factor: float = .5
    lr_min: float = 2e-6
    checks_after_reduction: int = 2
    best_mae: float = math.inf
    anchor_mae: float = math.inf
    bad_checks: int = 0
    validation_checks: int = 0
    last_reduction_check: int | None = None

    def observe(self, mae, epoch, optimizers):
        if not math.isfinite(mae):
            raise ValueError('finite patient-mean validation MAE required')
        self.validation_checks += 1
        improved = mae < self.best_mae
        if improved:
            self.best_mae = mae
        progress = mae <= self.anchor_mae-self.progress_delta_hu
        if progress:
            self.anchor_mae = mae
            self.bad_checks = 0
        else:
            self.bad_checks += 1
        stop = (epoch >= self.minimum_epochs and self.bad_checks >= self.patience_checks
                and self.last_reduction_check is not None
                and self.validation_checks-self.last_reduction_check >= self.checks_after_reduction)
        reduced = False
        if not stop and self.bad_checks > 0 and self.bad_checks % 2 == 0:
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    previous = group['lr']
                    group['lr'] = max(self.lr_min, previous*self.lr_factor)
                    reduced |= group['lr'] < previous
            if reduced:
                self.last_reduction_check = self.validation_checks
        return {'checkpoint_improved': improved, 'substantial_progress': progress,
                'stop': stop, 'lr_reduced': reduced,
                'learning_rates': [[g['lr'] for g in o.param_groups] for o in optimizers],
                'bad_checks': self.bad_checks}

    def state_dict(self):
        return asdict(self)

    def load_state_dict(self, state):
        for key, value in state.items():
            if key not in self.__dataclass_fields__:
                raise ValueError('unexpected controller field: '+key)
            setattr(self, key, value)
