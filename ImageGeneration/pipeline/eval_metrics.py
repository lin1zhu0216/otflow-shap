
import torch
import numpy as np
from sklearn.metrics import auc

class Evaluator:
    """
    Toolbox for evaluating Shapley Explanations.
    """
    def __init__(self, classifier_wrapper):
        self.classifier = classifier_wrapper
        self.classifier.eval()

    def compute_efficiency(self, shapley_map, logit_diff):
        """
        Exp 1: Axiom Sanity Check (Efficiency)
        Measure Gap = |Sum(Phi) - (f(x) - f(z))|
        
        Args:
           shapley_map: (B, C, H, W)
           logit_diff: (B,)  -> logits_data - logits_noise
        Returns:
           mae: Mean Absolute Error
           relative_error: MAE / Mean(|logit_diff|)
        """
        # Sum over C,H,W
        shapley_sum = shapley_map.view(shapley_map.size(0), -1).sum(dim=1)
        
        diff = torch.abs(shapley_sum - logit_diff)
        mae = diff.mean().item()
        
        denom = torch.abs(logit_diff).mean().item() + 1e-6
        rel_error = mae / denom
        
        return mae, rel_error

    def compute_action_stats(self, action_values):
        """
        Exp 3: Canonicality (Kinetic Energy)
        Args:
            action_values: (B,) tensor of kinetic energies
        Returns:
            mean, std
        """
        return action_values.mean().item(), action_values.std().item()

    def deletion_game(self, x, shapley_map, target_class, steps=20, mask_val=0.0):
        """
        Exp 5: Faithfulness (Deletion Game / MoRF)
        Iteratively remove most important pixels. Lower AUC is better.
        
        Args:
            x: (B, C, H, W) original images [-1, 1]
            shapley_map: (B, C, H, W) importance
            target_class: (B,)
            steps: number of perturbation steps
            mask_val: Value to replace removed pixels (0.0 = Grey in [-1,1] space)
        Returns:
            mean_auc: Area Under Curve of probability drop.
            scores_hist: (Steps+1, B) probability history.
        """
        B, C, H, W = x.shape
        total_pixels = H * W
        step_size = total_pixels // steps
        
        # 1. Rank pixels by importance (Sum of abs attribution across channels)
        # Note: Some use sum, some use max. Sum is standard for Shapley.
        attr_flat = shapley_map.sum(dim=1).view(B, -1) # (B, H*W)
        
        # Descending definition for Deletion (Remove MOST important first)
        sorted_indices = torch.argsort(attr_flat, dim=1, descending=True)
        
        scores_hist = []
        x_curr = x.clone()
        
        # Initial Score
        with torch.no_grad():
            logits = self.classifier(x_curr)
            probs = torch.softmax(logits, dim=1)
            init_prob = probs.gather(1, target_class.view(-1, 1)).squeeze()
            scores_hist.append(init_prob.cpu().numpy())
            
        # Perturbation Loop
        for i in range(steps):
            start_idx = i * step_size
            end_idx = min((i + 1) * step_size, total_pixels)
            if i == steps - 1: end_idx = total_pixels
            
            # Mask pixels
            for b in range(B):
                idx_to_mask = sorted_indices[b, start_idx:end_idx]
                
                # We mask all channels for that pixel location
                # Reshape x_curr to (B, C, H*W) easily
                # x_curr[b, :, idx_to_mask] is not valid syntax for 1D idx on 2D tensor
                # So we flatten spatial dims
                x_flat = x_curr[b].view(C, -1)
                x_flat[:, idx_to_mask] = mask_val
                x_curr[b] = x_flat.view(C, H, W)
            
            # Predict
            with torch.no_grad():
                logits = self.classifier(x_curr)
                probs = torch.softmax(logits, dim=1)
                curr_prob = probs.gather(1, target_class.view(-1, 1)).squeeze()
                scores_hist.append(curr_prob.cpu().numpy())
                
        scores_hist = np.array(scores_hist) # (Steps+1, B)
        
        # Calculate AUC per sample
        aucs = []
        x_axis = np.linspace(0, 1, steps + 1)
        for b in range(B):
            auc_val = auc(x_axis, scores_hist[:, b])
            aucs.append(auc_val)
            
        return np.mean(aucs), scores_hist

    def insertion_game(self, x, shapley_map, target_class, steps=20, background_val=0.0):
        """
        Exp 5: Faithfulness (Insertion Game / LeRF)
        Start from grey, add important pixels back. Higher AUC is better.
        """
        B, C, H, W = x.shape
        total_pixels = H * W
        step_size = total_pixels // steps
        
        attr_flat = shapley_map.sum(dim=1).view(B, -1)
        # Insertion: Add MOST important first (Same sorting as Deletion, just different starting point)
        sorted_indices = torch.argsort(attr_flat, dim=1, descending=True)
        
        scores_hist = []
        # Start with Background (Grey)
        x_curr = torch.ones_like(x) * background_val
        
        # Initial Score (Grey image)
        with torch.no_grad():
            logits = self.classifier(x_curr)
            probs = torch.softmax(logits, dim=1)
            init_prob = probs.gather(1, target_class.view(-1, 1)).squeeze()
            scores_hist.append(init_prob.cpu().numpy())
            
        for i in range(steps):
            start_idx = i * step_size
            end_idx = min((i + 1) * step_size, total_pixels)
            if i == steps - 1: end_idx = total_pixels
            
            for b in range(B):
                idx_to_add = sorted_indices[b, start_idx:end_idx]
                
                # Copy pixels from Original X to x_curr
                x_orig_flat = x[b].view(C, -1)
                x_curr_flat = x_curr[b].view(C, -1)
                
                x_curr_flat[:, idx_to_add] = x_orig_flat[:, idx_to_add]
                
                x_curr[b] = x_curr_flat.view(C, H, W)
                
            with torch.no_grad():
                logits = self.classifier(x_curr)
                probs = torch.softmax(logits, dim=1)
                curr_prob = probs.gather(1, target_class.view(-1, 1)).squeeze()
                scores_hist.append(curr_prob.cpu().numpy())
                
        scores_hist = np.array(scores_hist)
        
        aucs = []
        x_axis = np.linspace(0, 1, steps + 1)
        for b in range(B):
            aucs.append(auc(x_axis, scores_hist[:, b]))
            
        return np.mean(aucs), scores_hist
