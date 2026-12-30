from evals.base import Evaluator


class RWKUEvaluator(Evaluator):
    """RWKU forget, neighbor, membership and utility evaluation."""

    def __init__(self, eval_cfg, **kwargs):
        super().__init__("RWKU", eval_cfg, **kwargs)

    def summarize(self, logs):
        summary = super().summarize(logs)
        for name in self.metrics:
            summary.update(logs.get(name, {}).get("summary", {}))
        return summary
