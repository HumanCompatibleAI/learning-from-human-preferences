#!/usr/bin/env python3
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import unittest
import torch
import termcolor
import numpy as np
from numpy import exp, log
from numpy.testing import (assert_allclose, assert_approx_equal,
                           assert_array_equal, assert_raises)

from drlhp.reward_predictor import RewardPredictorNetwork
from drlhp.reward_predictor_core_network import NetCNN


class TestRewardPredictor(unittest.TestCase):

    def setUp(self):
        self.create_reward_predictor(dropout=0.5, batchnorm=True)
        termcolor.cprint(self._testMethodName, 'red')
        torch.manual_seed(42)
        np.random.seed(42)

    def create_reward_predictor(self, dropout, batchnorm):
        self.rpn = RewardPredictorNetwork(
            core_network_cls=NetCNN,
            batchnorm=batchnorm, 
            dropout=dropout,
            obs_shape=(84, 84, 4))
        self.optimizer = torch.optim.Adam(self.rpn.parameters(), lr=1e-3)

    def tearDown(self):
        del self.rpn
        del self.optimizer

    def test_weight_sharing(self):
        """
        Check that both legs of the network give the same reward output
        for the same segment input.
        """
        self.create_reward_predictor(dropout=0.0, batchnorm=True)

        s = 255 * np.random.rand(100, 84, 84, 4)
        s_tensor = torch.from_numpy(s).float().unsqueeze(0)  # Add batch dim
        
        # Test in eval mode (no dropout)
        self.rpn.eval()
        with torch.no_grad():
            r1, r2, rs1, rs2, pred = self.rpn(s_tensor, s_tensor)
        
        # Check r1 != 0.0
        assert_raises(AssertionError, assert_array_equal, 
                     r1.numpy(), np.zeros_like(r1.numpy()))
        # Check that same inputs give same outputs
        assert_allclose(r1.numpy(), r2.numpy())
        assert_allclose(rs1.numpy(), rs2.numpy())

    def test_batchnorm_sharing(self):
        """
        Check that batchnorm statistics work correctly between the two legs.
        """
        n_frames = 20
        s1 = 255 * np.random.normal(loc=1.0, size=(n_frames, 84, 84, 4))
        s2 = 255 * np.random.normal(loc=-1.0, size=(n_frames, 84, 84, 4))
        
        s1_tensor = torch.from_numpy(s1).float().unsqueeze(0)
        s2_tensor = torch.from_numpy(s2).float().unsqueeze(0)
        pref_tensor = torch.tensor([[0.0, 1.0]])
        
        # Train for a few steps
        self.rpn.train()
        for _ in range(5):
            self.optimizer.zero_grad()
            _, _, rs1, rs2, _ = self.rpn(s1_tensor, s2_tensor)
            rs = torch.stack([rs1, rs2], dim=1)
            loss = torch.nn.functional.cross_entropy(rs, pref_tensor)
            loss.backward()
            self.optimizer.step()
        
        # Test that same input gives same output
        self.rpn.eval()
        with torch.no_grad():
            r1, r2, rs1, rs2, pred = self.rpn(s1_tensor, s1_tensor)
        
        assert_raises(AssertionError, assert_array_equal, 
                     r1.numpy(), np.zeros_like(r1.numpy()))
        assert_allclose(r1[0].numpy(), r2[0].numpy(), rtol=1e-5)

    def test_loss(self):
        """
        Check that the loss is calculated correctly.
        """
        # Hack to ensure numerical stability
        rs1_val = rs2_val = 100
        n_frames = 20
        
        while rs1_val > 50 or rs2_val > 50:
            s1 = 255 * np.random.normal(loc=1.0, size=(n_frames, 84, 84, 4))
            s2 = 255 * np.random.normal(loc=-1.0, size=(n_frames, 84, 84, 4))
            
            s1_tensor = torch.from_numpy(s1).float().unsqueeze(0)
            s2_tensor = torch.from_numpy(s2).float().unsqueeze(0)
            
            self.rpn.eval()
            with torch.no_grad():
                _, _, rs1, rs2, _ = self.rpn(s1_tensor, s2_tensor)
                rs1_val = rs1.item()
                rs2_val = rs2.item()

        prefs = [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]
        for pref in prefs:
            pref_tensor = torch.tensor([pref])
            
            self.rpn.eval()
            with torch.no_grad():
                _, _, rs1, rs2, _ = self.rpn(s1_tensor, s2_tensor)
                rs = torch.stack([rs1, rs2], dim=1)
                loss = torch.nn.functional.cross_entropy(rs, pref_tensor)
            
            rs1_val = rs1.item()
            rs2_val = rs2.item()
            loss_val = loss.item()
            
            p_s1_s2 = exp(rs1_val) / (exp(rs1_val) + exp(rs2_val))
            p_s2_s1 = exp(rs2_val) / (exp(rs1_val) + exp(rs2_val))
            
            expected = -(pref[0] * log(p_s1_s2) + pref[1] * log(p_s2_s1))
            assert_approx_equal(loss_val, expected, significant=3)

    def test_batches(self):
        """
        Present a batch of two trajectories and check that we get the same
        results as if we'd presented the trajectories individually.
        """
        n_segs = 2
        n_frames = 20
        prefs = [[0., 1.], [1., 0.]]
        s1s = []
        s2s = []
        for _ in range(n_segs):
            s1 = 255 * np.random.normal(loc=1.0, size=(n_frames, 84, 84, 4))
            s2 = 255 * np.random.normal(loc=-1.0, size=(n_frames, 84, 84, 4))
            s1s.append(s1)
            s2s.append(s2)

        # Step 1: present all trajectories as one big batch
        s1s_batch_tensor = torch.from_numpy(np.array(s1s)).float()
        s2s_batch_tensor = torch.from_numpy(np.array(s2s)).float()
        prefs_tensor = torch.tensor(prefs)
        
        self.rpn.eval()
        with torch.no_grad():
            r1_batch, r2_batch, rs1_batch, rs2_batch, pred_batch = \
                self.rpn(s1s_batch_tensor, s2s_batch_tensor)
            rs_batch = torch.stack([rs1_batch, rs2_batch], dim=1)
            loss_batch = torch.nn.functional.cross_entropy(rs_batch, prefs_tensor)

        # Step 2: present trajectories individually
        rs1_nobatch = []
        rs2_nobatch = []
        pred_nobatch = []
        loss_nobatch_list = []
        
        for i in range(n_segs):
            s1_tensor = torch.from_numpy(s1s[i]).float().unsqueeze(0)
            s2_tensor = torch.from_numpy(s2s[i]).float().unsqueeze(0)
            pref_tensor = torch.tensor([prefs[i]])
            
            with torch.no_grad():
                _, _, rs1, rs2, pred = self.rpn(s1_tensor, s2_tensor)
                rs = torch.stack([rs1, rs2], dim=1)
                loss = torch.nn.functional.cross_entropy(rs, pref_tensor)
            
            rs1_nobatch.append(rs1.item())
            rs2_nobatch.append(rs2.item())
            pred_nobatch.append(pred[0].numpy())
            loss_nobatch_list.append(loss.item())
        
        # Average the losses (cross_entropy averages across the batch)
        loss_nobatch = np.mean(loss_nobatch_list)

        # Compare
        assert_allclose(rs1_batch.numpy(), rs1_nobatch, atol=1e-5)
        assert_allclose(rs2_batch.numpy(), rs2_nobatch, atol=1e-5)
        assert_allclose(pred_batch.numpy(), pred_nobatch, atol=1e-5)
        assert_approx_equal(loss_batch.item(), loss_nobatch, significant=4)

    def test_training(self):
        """
        Present two trajectories with different preferences and see whether
        training really does work.

        Note: because of variations in training, this test does not always pass.
        """
        n_frames = 20
        s1 = 255 * np.random.normal(loc=1.0, size=(n_frames, 84, 84, 4))
        s2 = 255 * np.random.normal(loc=-1.0, size=(n_frames, 84, 84, 4))
        
        s1_tensor = torch.from_numpy(s1).float().unsqueeze(0)
        s2_tensor = torch.from_numpy(s2).float().unsqueeze(0)

        prefs = [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]
        for pref in prefs:
            print("Preference", pref)
            pref_tensor = torch.tensor([pref])
            
            # Reset network
            self.create_reward_predictor(dropout=0.5, batchnorm=True)
            
            # Train
            self.rpn.train()
            for _ in range(150):
                self.optimizer.zero_grad()
                _, _, rs1, rs2, _ = self.rpn(s1_tensor, s2_tensor)
                rs = torch.stack([rs1, rs2], dim=1)
                loss = torch.nn.functional.cross_entropy(rs, pref_tensor)
                loss.backward()
                self.optimizer.step()
            
            # Evaluate
            self.rpn.eval()
            with torch.no_grad():
                _, _, rs1, rs2, _ = self.rpn(s1_tensor, s2_tensor)
            
            rs1_val = rs1.item()
            rs2_val = rs2.item()
            
            if pref[0] > pref[1]:
                self.assertGreater(rs1_val - rs2_val, 5)
            elif pref[1] > pref[0]:
                self.assertGreater(rs2_val - rs1_val, 5)
            elif pref[0] == pref[1]:
                self.assertLess(abs(rs2_val - rs1_val), 5)

    def test_training_batches(self):
        """
        Check that after training with a batch of 4 segments, each with their own preferences,
        the predicted preference for each of the segments is as expected.
        """
        n_frames = 20
        s1s = 255 * np.random.normal(loc=1.0, size=(4, n_frames, 84, 84, 4))
        s2s = 255 * np.random.normal(loc=-1.0, size=(4, n_frames, 84, 84, 4))
        prefs = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        
        s1s_tensor = torch.from_numpy(s1s).float()
        s2s_tensor = torch.from_numpy(s2s).float()
        prefs_tensor = torch.tensor(prefs)
        
        # Train
        self.rpn.train()
        for i in range(100):
            if i % 10 == 0:
                print(f"Training {i}/100")
            self.optimizer.zero_grad()
            _, _, rs1, rs2, _ = self.rpn(s1s_tensor, s2s_tensor)
            rs = torch.stack([rs1, rs2], dim=1)
            loss = torch.nn.functional.cross_entropy(rs, prefs_tensor)
            loss.backward()
            self.optimizer.step()
        
        # Evaluate
        self.rpn.eval()
        with torch.no_grad():
            _, _, _, _, preds = self.rpn(s1s_tensor, s2s_tensor)
        
        preds_np = preds.numpy()
        assert_allclose(preds_np[0], [1., 0.], atol=1e-1)
        assert_allclose(preds_np[1], [1., 0.], atol=1e-1)
        assert_allclose(preds_np[2], [0., 1.], atol=1e-1)
        assert_allclose(preds_np[3], [0., 1.], atol=1e-1)

    def test_accuracy(self):
        """
        Test accuracy calculation.
        """
        n_frames = 20
        batch_n = 16
        s1s = 255 * np.random.normal(loc=1.0, size=(batch_n, n_frames, 84, 84, 4))
        s2s = 255 * np.random.normal(loc=-1.0, size=(batch_n, n_frames, 84, 84, 4))
        possible_prefs = [[1.0, 0.0], [0.0, 1.0]]
        possible_prefs = np.array(possible_prefs)
        prefs = possible_prefs[np.random.choice([0, 1], size=batch_n)]
        
        s1s_tensor = torch.from_numpy(s1s).float()
        s2s_tensor = torch.from_numpy(s2s).float()
        prefs_tensor = torch.tensor(prefs)
        
        # Steer away from chance performance
        self.rpn.train()
        for _ in range(5):
            self.optimizer.zero_grad()
            _, _, rs1, rs2, _ = self.rpn(s1s_tensor, s2s_tensor)
            rs = torch.stack([rs1, rs2], dim=1)
            loss = torch.nn.functional.cross_entropy(rs, prefs_tensor)
            loss.backward()
            self.optimizer.step()
        
        # Evaluate
        self.rpn.eval()
        with torch.no_grad():
            _, _, _, _, preds = self.rpn(s1s_tensor, s2s_tensor)
        
        preds_np = preds.numpy()
        n_correct = 0
        for pref, pred in zip(prefs, preds_np):
            if (pref[0] == 1.0 and pred[0] > pred[1]) or \
               (pref[1] == 1.0 and pred[1] > pred[0]):
                n_correct += 1
        accuracy_expected = n_correct / batch_n
        
        # Compute accuracy using PyTorch
        with torch.no_grad():
            preds_correct = (torch.argmax(prefs_tensor, dim=1) == 
                           torch.argmax(preds, dim=1))
            accuracy_actual = preds_correct.float().mean().item()
        
        assert_approx_equal(accuracy_actual, accuracy_expected)


if __name__ == '__main__':
    unittest.main()
