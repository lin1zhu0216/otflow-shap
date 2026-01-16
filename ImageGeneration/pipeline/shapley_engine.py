
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from scipy import integrate
import numpy as np

class ClassifierWrapper(nn.Module):
    """
    Differentiable Wrapper to connect 32x32 Flow output to Pretrained ResNet.
    
    Pipeline:
    1. Input (B, 3, 32, 32) -> Interpolate to (256, 256)
    2. Pass through (Data is already in [-1, 1])
    3. ResNet Forward -> Logits
    """
    def __init__(self, classifier_model):
        super().__init__()
        self.classifier = classifier_model

    def forward(self, x):
        # 1. Interpolate
        # Note: Mode 'bicubic' requires 4D input
        # Target resolution is 256x256 as per classifier training
        x_resized = F.interpolate(x, size=(256, 256), mode='bicubic', align_corners=False)
        
        # 2. No Normalization needed
        # Both Flow and Classifier operate in [-1, 1] space.
        # Flow output is [-1, 1].
        # Classifier was trained with Normalize(0.5, 0.5) on [0, 1] inputs, resulting in [-1, 1].
        
        # 3. Forward
        logits = self.classifier(x_resized)
        return logits

class FlowShapleyIntegrator:
    """
    Core Engine for On-Manifold Shapley Attribution.
    Handles the ODE Inversion and Attribution Integration.
    """
    def __init__(self, flow_model, classifier_wrapper):
        """
        Args:
            flow_model: The Rectified Flow model (drift network).
            classifier_wrapper: Instance of ClassifierWrapper.
        """
        self.flow_model = flow_model
        self.classifier = classifier_wrapper
        self.T = 1.0
        self.eps = 1e-3 # Small epsilon for numerical stability

    def get_drift(self, x, t):
        """
        Helper to query flow model drift.
        Handles the specific scaling (t * 999) used in this repo.
        """
        # Ensure t is a tensor compatible with x
        if isinstance(t, float) or isinstance(t, int):
             t_tensor = torch.ones(x.shape[0], device=x.device) * t
        else:
             t_tensor = t
             
        # Scale t by 999 as per Rectified Flow repo convention
        return self.flow_model(x, t_tensor * 999)

    def invert(self, x_data, return_trajectory=False):
        """
        Inversion Step: Find z_specific by solving ODE from t=1 to t=0.
        Uses RK45 via scipy for high precision.
        
        Args:
            x_data: Batch of images (B, C, H, W) at t=1.
            return_trajectory: If True, returns (z_specific, trajectory_list).
        Returns:
            z_specific: Latent code at t=0.
        """
        device = x_data.device
        shape = x_data.shape
        batch_size = shape[0]
        
        # Define ODE function for Scipy
        def ode_func(t, x_flat):
            # t goes from 1 to 0
            x_tensor = torch.from_numpy(x_flat.reshape(shape)).to(device).float()
            with torch.no_grad():
                # For inversion (reverse=True logic in sde_lib), dX_t = v(X_t, t) dt
                # Integrating backwards means dt is negative. 
                # Scipy solve_ivp handles time direction if t_eval is set or t_span is (1, 0).
                # Drift v(x, t) is the velocity.
                v = self.get_drift(x_tensor, t)
            return v.detach().cpu().numpy().flatten()

        x_flat_init = x_data.detach().cpu().numpy().flatten()
        
        # Solve from t=1 to t=eps
        t_span = (self.T, self.eps)
        t_eval = None
        if return_trajectory:
            # Evaluate at 10 evenly spaced points
            t_eval = np.linspace(self.T, self.eps, 10)

        sol = integrate.solve_ivp(
            fun=ode_func, 
            t_span=t_span, 
            y0=x_flat_init, 
            method='RK45',
            rtol=1e-5, 
            atol=1e-5,
            t_eval=t_eval
        )
        
        z_last = sol.y[:, -1].reshape(shape)
        z_tensor = torch.from_numpy(z_last).to(device).float()
        
        if return_trajectory:
            # sol.y is (FlattenedDim, TimeSteps)
            traj = []
            for i in range(sol.y.shape[1]):
                step_img = sol.y[:, i].reshape(shape)
                traj.append(step_img)
            return z_tensor, traj
            
        return z_tensor

    def attribute(self, z_init, target_classes, steps=100, return_trajectory=False):
        """
        Attribution Step: Integrate gradient * velocity from t=0 to t=1.
        Also calculates Action (Kinetic Energy) along the path.
        
        Args:
            z_init: Starting latent code (B, C, H, W) at t=0.
            target_classes: Tensor of target class indices (B,).
            steps: Number of Euler integration steps.
            return_trajectory: If True, returns (shapley, action, trajectory_list).
        Returns:
            shapley_values: Accumulated attribution (B, C, H, W).
            action_value: Total kinetic energy of the path (B,).
        """
        x = z_init.detach().clone()
        x.requires_grad_(True)
        
        device = x.device
        dt = (self.T - self.eps) / steps
        
        shapley_accum = torch.zeros_like(x)
        action_accum = torch.zeros(x.shape[0], device=device)
        
        trajectory = []
        if return_trajectory:
            trajectory.append(x.detach().cpu().numpy())
        
        # Euler Integration Loop
        for i in range(steps):
            t_curr = i * dt + self.eps
            
            # 1. Calculate Classifier Gradient g_t = grad(f(x_t))
            # We need to enable grad for x just for this computation
            if not x.requires_grad:
                x.requires_grad_(True)
                
            logits = self.classifier(x)
            
            # Select logits for target classes
            # logits: (B, NumClasses)
            # target_logits: (B,)
            target_logits = logits.gather(1, target_classes.view(-1, 1)).squeeze()
            
            # Compute gradients
            # We sum target_logits to make backward work for batch
            grads = torch.autograd.grad(target_logits.sum(), x, create_graph=False)[0]
            
            # 2. Calculate Velocity v_t
            with torch.no_grad():
                v = self.get_drift(x, t_curr)
            
            # 3. Accumulate Shapley Integral: phi += g_t * v_t * dt
            # Element-wise multiplication
            shapley_update = grads.detach() * v * dt
            shapley_accum += shapley_update
            
            # 4. Accumulate Action (Kinetic Energy): A += ||v||^2 * dt
            # Sum over C, H, W for energy per image
            v_sq = torch.sum(v.view(v.shape[0], -1) ** 2, dim=1) 
            action_accum += v_sq * dt
            
            # 5. Update x for next step: x_{t+1} = x_t + v_t * dt
            with torch.no_grad():
                x = x + v * dt
                
            if return_trajectory and (i % (steps // 10) == 0 or i == steps - 1):
                trajectory.append(x.detach().cpu().numpy())
                
        if return_trajectory:
            return shapley_accum, action_accum, trajectory
            
        return shapley_accum, action_accum
