"""Lazy model loading shared by image and sequence experiments."""
from pathlib import Path


def make_loader(files, batch_size, workers):
    from anomalib.data import PredictDataset
    from torch.utils.data import DataLoader

    if not files:
        raise ValueError("Cannot build an empty image loader")
    ds = PredictDataset(path=files[0])
    ds.image_filenames = list(files)
    return DataLoader(ds, batch_size=batch_size, num_workers=workers, collate_fn=ds.collate_fn)


class PatchcorePredictor:
    def __init__(self, checkpoint, work_dir, batch=8, workers=0, accelerator="auto", pre_trained=True, image_size=None):
        from anomalib.engine import Engine
        from anomalib.models import Patchcore

        preprocessing = {} if image_size is None else {"pre_processor": Patchcore.configure_pre_processor(image_size=(image_size, image_size))}
        self.model = Patchcore(pre_trained=pre_trained, **preprocessing, post_processor=False,
                               evaluator=False, visualizer=False)
        self.engine = Engine(default_root_dir=str(work_dir), logger=False,
                             enable_progress_bar=False, accelerator=accelerator, devices=1)
        self.checkpoint = str(checkpoint)
        self.batch, self.workers = batch, workers
        self.first = True

    def __call__(self, files):
        predictions = self.engine.predict(
            model=self.model, dataloaders=make_loader(files, self.batch, self.workers),
            ckpt_path=self.checkpoint if self.first else None)
        self.first = False
        scores = {}
        for batch in predictions:
            for path, score in zip(batch.image_path, batch.pred_score.reshape(-1).tolist()):
                scores[str(Path(path).resolve())] = float(score)
        return [scores[str(Path(path).resolve())] for path in files]

