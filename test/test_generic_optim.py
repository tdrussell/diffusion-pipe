import unittest

import torch

from optimizers.generic_optim import GenericOptim


class TestSubspaceMomentum(unittest.TestCase):
    def test_projection_refresh_resets_and_keeps_new_momentum(self):
        p = torch.nn.Parameter(torch.zeros(3, 2))
        optimizer = GenericOptim(
            [{"params": [p], "rank": 1, "update_proj_gap": 2, "proj_type": "topk"}],
            lr=1.0,
            betas=(0.5, 0.9),
            correct_bias=False,
            momentum_type="sm",
            second_moment_type="none",
        )

        # The first projection selects row 0. At step 2 it switches to row 1.
        p.grad = torch.tensor([[4., 0.], [0., 1.], [0., 0.]])
        optimizer.step()
        p.grad = torch.tensor([[0., 1.], [3., 0.], [0., 0.]])
        optimizer.step()

        torch.testing.assert_close(p[1], torch.tensor([-1.5, -1.]))
        torch.testing.assert_close(optimizer.state[p]["exp_avg"], torch.tensor([[1.5, 0.]]))

        # The next update uses the momentum saved by the refresh.
        p.grad = torch.tensor([[1., 0.], [2., 1.], [0., 0.]])
        optimizer.step()
        torch.testing.assert_close(p[1], torch.tensor([-3.25, -1.5]))
