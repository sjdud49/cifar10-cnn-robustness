"""Offline smoke tests: no dataset download required."""
import unittest
import torch
from torch.utils.data import DataLoader, TensorDataset
from models import make_model
from experiment import normalize, corrupt, train_epoch, evaluate


class SmokeTests(unittest.TestCase):
    def test_models_and_training(self):
        torch.manual_seed(42)
        x = torch.rand(8, 3, 32, 32)
        y = torch.arange(8) % 10
        loader = DataLoader(TensorDataset(x, y), batch_size=4)
        for name in ("mlp", "cnn", "cnn_aug"):
            model = make_model(name)
            self.assertEqual(model(normalize(x)).shape, (8, 10))
            optimizer = torch.optim.Adam(model.parameters())
            loss, accuracy = train_epoch(model, loader, optimizer, "cpu")
            self.assertTrue(torch.isfinite(torch.tensor(loss)).item())
            self.assertTrue(0 <= accuracy <= 1)
            _, accuracy, matrix = evaluate(model, loader, "cpu", 0.1)
            self.assertEqual(matrix.sum(), 8)
            self.assertAlmostEqual(matrix.trace() / 8, accuracy)

    def test_noise(self):
        x = torch.full((2, 3, 32, 32), 0.5)
        self.assertTrue(torch.equal(x, corrupt(x, 0, torch.Generator())))
        a = corrupt(x, 0.2, torch.Generator().manual_seed(12))
        b = corrupt(x, 0.2, torch.Generator().manual_seed(12))
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(a.min() >= 0 and a.max() <= 1)


if __name__ == "__main__":
    unittest.main()
