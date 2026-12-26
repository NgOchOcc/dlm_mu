from transformers.trainer_callback import PrinterCallback, ProgressCallback

_DROP = frozenset({"total_flos", "epoch", "step", "num_input_tokens_seen"})
_CORE = (("loss", "loss"), ("grad_norm", "gnorm"), ("learning_rate", "lr"))


def _value(label, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if label == "lr":
        return f"{value:.1e}"
    if label == "gnorm":
        return f"{value:.2f}"
    if float(value).is_integer() and abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.4f}"


def _prefix(state):
    epoch = f"ep {state.epoch:.2f}" if state.epoch is not None else "ep -"
    if state.max_steps:
        return f"{epoch} {state.global_step}/{state.max_steps}"
    return f"{epoch} step {state.global_step}"


def _summary(logs, state):
    parts = [
        f"done {state.global_step} steps",
        f"{logs['train_runtime'] / 60:.1f} min",
    ]
    if "train_samples_per_second" in logs:
        parts.append(f"{logs['train_samples_per_second']:.2f} samples/s")
    if "train_loss" in logs:
        parts.append(f"mean loss {logs['train_loss']:.4f}")
    return "  |  ".join(parts)


def format_logs(logs, state):
    logs = {key: value for key, value in logs.items() if key not in _DROP}
    if "train_runtime" in logs:
        return _summary(logs, state)

    prefix = _prefix(state)
    if any(key.startswith("eval_") for key in logs):
        logs = {key.removeprefix("eval_"): value for key, value in logs.items()}
        prefix = f"eval {prefix}"

    fields = [(label, logs.pop(key)) for key, label in _CORE if key in logs]
    fields += [(key.rsplit("/", 1)[-1], value) for key, value in logs.items()]
    if not fields:
        return None
    body = " ".join(f"{label}={_value(label, value)}" for label, value in fields)
    return f"{prefix} {body}"


class DiffusionProgressCallback(ProgressCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or self.training_bar is None:
            return
        line = format_logs(logs or {}, state)
        if line:
            self.training_bar.write(line)


class DiffusionPrinterCallback(PrinterCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero:
            return
        line = format_logs(logs or {}, state)
        if line:
            print(line, flush=True)
