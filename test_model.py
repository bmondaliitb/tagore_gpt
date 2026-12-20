import unittest
import torch
from train import batch
from model import GPT


class TestGPT(unittest.TestCase):
    def test_shift(self):
        x, y = batch(torch.arange(40), 4, 8)
        torch.testing.assert_close(x + 1, y)

    def test_mask(self):
        model = GPT(12, context=8, width=16, layers=2).eval()
        x = torch.arange(8)[None, :]
        before = model(x)
        self.assertEqual(before.shape, (1, 8, 12))
        x[:, 4:] = 10
        torch.testing.assert_close(before[:, :4], model(x)[:, :4])


if __name__ == "__main__":
    unittest.main()
