"""Run with: python -m unittest discover -s src/tests -v"""
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from src.config import FEATURES, TARGETS
from src.data import metrics, load_dataset, transform_fold
from src.models import RateNetwork, fit_evaluate


class CoreTests(unittest.TestCase):
    def test_metrics_use_test_iqr(self):
        true = np.tile(np.array([0., 1., 2., 3.])[:, None], (1, 3))
        pred = true + 0.75
        rmse, nrmse = metrics(true, pred)
        self.assertTrue(np.allclose(rmse, .75))
        self.assertTrue(np.allclose(nrmse, .75 / 1.5))

    def test_validation_scaling_excludes_validation_outlier(self):
        train_x = np.tile(np.arange(10)[:, None], (1, 7))
        val_x = np.full((2, 7), 100000)
        train_y = np.tile(np.arange(10)[:, None], (1, 3))
        val_y = np.tile(np.arange(2)[:, None], (1, 3))
        fold = transform_fold(train_x, val_x, train_y, val_y)
        self.assertTrue(np.allclose(fold.x_train.mean(0), 0, atol=1e-6))
        self.assertTrue(np.min(fold.x_valid) > 10000)

    def test_three_outputs(self):
        import torch
        net = RateNetwork((12, 6), 'relu')
        self.assertEqual(tuple(net(torch.zeros((5, 7))).shape), (5, 3))

    def test_load_contract(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'synthetic_unit_test_only.csv'
            df = pd.DataFrame(np.random.default_rng(21).normal(size=(25, 10)),
                              columns=FEATURES+TARGETS)
            df.to_csv(p, index=False)
            frame, x, y = load_dataset(p)
            self.assertEqual((len(frame), x.shape, y.shape), (25, (25, 7), (25, 3)))

    def test_fit_small_data(self):
        rng=np.random.default_rng(44)
        x=rng.normal(size=(40,7))
        y=np.column_stack([x[:,0]+rng.normal(0,0.1,40),
                           x[:,1]+rng.normal(0,0.1,40),
                           x[:,2]+rng.normal(0,0.1,40)])
        hp={'hidden_layers':(8,), 'activation':'relu','learning_rate':0.001,
            'batch_size':16,'weight_decay':0.0}
        fit=fit_evaluate(x[:30],y[:30],x[30:],y[30:],hp,epochs=4,seed=44)
        self.assertEqual(fit.y_pred.shape,(10,3))
        self.assertEqual(len(fit.history),4)
        self.assertTrue(np.isfinite(fit.nrmse).all())


if __name__=='__main__': unittest.main()
