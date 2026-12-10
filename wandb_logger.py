"""Small wandb adapter exposing the comet_ml.Experiment methods that trainer.py already calls."""
import wandb


class WandbExperiment(object):
    def __init__(self, project, name=None, config=None, tags=None, entity=None, group=None, mode="online", dir=None):
        self.run = wandb.init(project=project, name=name, config=config, tags=tags, entity=entity or None,
                              group=group or None, mode=mode, dir=dir)
        self.run.define_metric("global_step")
        self.run.define_metric("epoch")
        self.run.define_metric("train_step*", step_metric="global_step")
        for prefix in ("train_epoch*", "valid_epoch*", "DA*"):
            self.run.define_metric(prefix, step_metric="epoch")

    def log_metric(self, name, value, step=None, epoch=None):
        if step is not None:
            self.run.log({name: value, "global_step": step})
        elif epoch is not None:
            self.run.log({name: value, "epoch": epoch})
        else:  # final / best values -> run summary
            self.run.summary[name] = value

    def log_parameters(self, params):
        self.run.config.update(params, allow_val_change=True)

    def add_tag(self, tag):
        self.run.tags = tuple(self.run.tags or ()) + (tag,)

    def set_name(self, name):
        self.run.name = name

    def log_curve(self, name, x, y):
        table = wandb.Table(data=[[float(a), float(b)] for a, b in zip(x, y)], columns=["x", "y"])
        self.run.log({name: wandb.plot.line(table, "x", "y", title=name)})

    def finish(self):
        self.run.finish()
