import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from leader.leadernet import LeaderIncentiveNet
from solver.solver import PMFG_OMD_Solver_MultiGroup, solve_multigroup
from visualization.visualizationh import compute_exploitability_multigroup


class AMID_Trainer_MultiGroup:
    def __init__(self, env, solvers, leader_lr=0.01, leader_loss_objective = "social_optimum" ):
        self.env     = env
        self.solvers = solvers

        # One leader network per group (shared optimizer)
        self.leader_nets = LeaderIncentiveNet(env.rows, env.cols, env.K).to(env.device)
        self.optimizer = optim.Adam(self.leader_nets.parameters(), lr=leader_lr)
        self.leader_loss_objective = leader_loss_objective 

        # Precompute base theta per group (distance-based)
        self.base_thetas = self._make_base_theta()


    # ── helpers ───────────────────────────────────────────────
    def _make_base_theta(self):
        theta = torch.tensor(self.env.dist_maps - self.env.dist_maps, device=self.env.device)
        theta[0, 2, 1] = -1.125
        theta[0, 0, 3] = -1.125

        theta[0, 2, 4] = 25.0  # Stronger incentive at the sink
        return theta

    def _prepare_input(self):
        """3*K channel grid image for all groups."""
        env = self.env
        channels = []
        for k in range(env.K):
            group = env.groups[k]
            obs_ch  = env.obstacles.float()
            sink_ch = torch.zeros((env.rows, env.cols), device=env.device)
            sink_ch[group["sink"][0], group["sink"][1]] = 1.0
            src_ch  = torch.zeros((env.rows, env.cols), device=env.device)
            src_ch[group["source"][0], group["source"][1]] = 1.0
            channels.extend([obs_ch, sink_ch, src_ch])
        return torch.stack(channels).unsqueeze(0)  # (1, 3*K, rows, cols)

    # ── leader objective ───────────────────────────────────────
    def leader_objective(self, final_flows, theta_leader):
        """
        Minimise total congestion + encourage all groups to reach their sinks.
        """
        total_social_reward = 0.0

        for h in range(self.solvers[0].H):
            # 1. Congestion cost: -alpha * L^2
            reward1 = -self.solvers[0].alpha  * (final_flows[h,:,:])
            reward = reward1 - reward1
            reward[0,1] = reward1[0,1]  # Incentivize the gap cell
            reward[2,3] = reward1[2,3]  # Incentivize the gap cell
            reward += self.base_thetas[0]
            reward += theta_leader[0]  # Add the learned incentive signal
            reward[2,4] = 0.0  
            
            # Reward per cell: (congestion + signal + entropy)
            # We multiply by density (final_flow) to get total reward for the population
            step_reward = torch.sum(final_flows[h,:,:] * (reward))
            total_social_reward += step_reward 

        # Leader minimizes the negative of total reward
        return -total_social_reward 
    
    def leader_objective_social_optimum(self, flows, theta_list, theta1_list):
        """
        Minimise total travel time .
        """
        L_total = torch.stack(flows).sum(dim=0)
        congestion = torch.sum(L_total ** 2)

        reg = sum(torch.sum(abs(t1)) for t1 in theta1_list)
        return congestion 
    
    def loss_follower(self, final_flows, theta_leader):

        total_social_reward = 0.0

        for h in range(self.solvers[0].H):
            reward1 = -self.solvers[0].alpha  * (final_flows[h,:,:])
            reward = reward1 - reward1
            reward[0,1] = reward1[0,1]  # Incentivize the gap cell
            reward[2,3] = reward1[2,3]  # Incentivize the gap cell
            reward += self.base_thetas[0]
            reward += theta_leader[0]  # Add the learned incentive signal
            reward[2,4] = 0.0  

            step_reward = torch.sum(final_flows[h,:,:] * (reward))
            total_social_reward += step_reward 

        return -total_social_reward
    
    def compute_loss_derivative_wrt_zeta(self, zeta, theta_leader):
        """
        """
        zeta_final = zeta.detach().clone().requires_grad_(True)

        policies = [s.get_policy(zeta_final) for s in self.solvers]


        flows   = [s.compute_population_flow(policies[k])
                   for k, s in enumerate(self.solvers)]
        
        final_flows = torch.stack(flows).sum(dim=0)

        loss = self.leader_objective(final_flows, theta_leader)

        grad_zeta = torch.autograd.grad(outputs=loss, inputs=zeta_final)[0]

        return grad_zeta
       
    def compute_loss_derivative_wrt_theta(self, final_flows, theta_leader):

        """
        Compute the gradient of the follower's loss with respect to the leader's incentive signal.
        """

        theta_leader_final = theta_leader.detach().clone().requires_grad_(True)

        loss = self.leader_objective(final_flows, theta_leader_final)
        grad_theta = torch.autograd.grad(outputs=loss, inputs=theta_leader_final)[0]

        return grad_theta
    

    def compute_exact_vjp_zeta(self, a_t, zeta, theta_leader):
        """
        Compute the exact vector-Jacobian product (VJP) of the follower's loss with respect to zeta.
        """
        zeta_final = zeta.detach().clone().requires_grad_(True)

        policies = [s.get_policy(zeta_final[0]) for s in self.solvers]

        flows   = [s.compute_population_flow(policies[k])
                   for k, s in enumerate(self.solvers)]
        
        L_total = torch.stack(flows).sum(dim=0)   # (H, rows, cols)
        
        q_outputs = []
        
        for k, solver in enumerate(self.solvers):
            q = solver.compute_q_values(
                flows[k], L_total, policies[k], theta_leader[k]
            )
            q_outputs.append(q)
        q_outputs = torch.stack(q_outputs, dim=0)
        q_outputs = q_outputs.view(-1, *q_outputs.shape[2:])  # Flatten K dimension for VJP computation
        
        # 4. Compute the exact isolated Vector-Jacobian Product
        vjp = torch.autograd.grad(
            outputs=q_outputs,
            inputs=zeta_final,
            grad_outputs=a_t,
            retain_graph=False
        )[0]

        return vjp.detach()

    def compute_exact_vjp_theta(self, a_t, zeta, theta_leader):
        """
        Compute the exact vector-Jacobian product (VJP) of the follower's loss with respect to theta_leader.
        """
        zeta_final = zeta.detach().clone().requires_grad_(True)
        theta_leader_final = theta_leader.detach().clone().requires_grad_(True)

        policies = [s.get_policy(zeta_final[0]) for s in self.solvers]

        flows   = [s.compute_population_flow(policies[k])
                   for k, s in enumerate(self.solvers)]
        
        L_total = torch.stack(flows).sum(dim=0)   # (H, rows, cols)
        
        q_outputs = []
        
        for k, solver in enumerate(self.solvers):
            q = solver.compute_q_values(
                flows[k], L_total, policies[k], theta_leader_final[k]
            )
            q_outputs.append(q)
        q_outputs = torch.stack(q_outputs, dim=0)

        q_outputs = q_outputs.view(-1, *q_outputs.shape[2:])  # Flatten K dimension for VJP computation
        # 4. Compute the exact isolated Vector-Jacobian Product
        vjp = torch.autograd.grad(
            outputs=q_outputs,
            inputs=theta_leader_final,
            grad_outputs=a_t,
            retain_graph=False
        )[0]

        return vjp.detach()
    


    # ── single training step ───────────────────────────────────
    def train_step(self):
        self.optimizer.zero_grad()

        inp  = self._prepare_input()
        
        theta_leader = self.leader_nets(inp)
        print("theta_leader", theta_leader.shape)

        theta_final = theta_leader + self.base_thetas  # (K, rows, cols)

        policies, flows, final_flows, all_zetas = solve_multigroup(self.solvers, theta_final)

        exp = compute_exploitability_multigroup(
        self.solvers, policies, flows, self.base_thetas
        )   

        print("exploitability:" ,exp)
        
        # Grab the final zeta and enable gradient tracking
        zeta_test = all_zetas[0, self.solvers[0].T].detach().clone().requires_grad_(True)

        # Test Step 1: Does policy depend on zeta?
        policies = [s.get_policy(zeta_test) for s in self.solvers]
        for i, pol in enumerate(policies):
            # Try to take gradient of a dummy sum of the policy
            dummy_loss = pol.sum()
            try:
                grad = torch.autograd.grad(dummy_loss, zeta_test, retain_graph=True)[0]
                print(f"Step 1 (Policy {i}): Gradient exists? {grad is not None and torch.any(grad != 0)}")
                print("zeta_test stats:", zeta_test.min().item(), zeta_test.max().item())
                print("policy saturation (max prob):", policies[0].max().item())
            except Exception as e:
                print(f"Step 1 (Policy {i}) Broke: {e}")

        # Test Step 2: Do flows depend on policy?
        flows = [s.compute_population_flow(pol) for s, pol in zip(self.solvers, policies)]
        for i, flow in enumerate(flows):
            dummy_loss = flow.sum()
            try:
                grad = torch.autograd.grad(dummy_loss, zeta_test, retain_graph=True)[0]
                print(f"Step 2 (Flow {i}): Gradient exists? {grad is not None and torch.any(grad != 0)}")
            except Exception as e:
                print(f"Step 2 (Flow {i}) Broke: {e}")

        # Test Step 3: Does final loss depend on flows?
        final_flows = torch.stack(flows).sum(dim=0)
        loss = self.leader_objective(final_flows, theta_final)
        try:
            grad = torch.autograd.grad(loss, zeta_test)[0]
            print(f"Step 3 (Final Loss): Gradient exists? {grad is not None and torch.any(grad != 0)}")
        except Exception as e:
            print(f"Step 3 (Final Loss) Broke: {e}")
        

        a_t = torch.zeros_like(all_zetas[0, 0], device=self.env.device)  # (H, K, rows, cols)
        s_t = torch.zeros_like(all_zetas[0, 0], device=self.env.device)

        s_t = self.compute_loss_derivative_wrt_theta(final_flows, theta_final)
        s_t = s_t - s_t
        a_t = - self.compute_loss_derivative_wrt_zeta(all_zetas[0, self.solvers[0].T], theta_final)

        for t in reversed(range(self.solvers[0].T)):
            zeta_t = all_zetas[:, t]

            vjp_zeta = self.compute_exact_vjp_zeta(a_t, zeta_t, theta_final)
            vjp_zeta = vjp_zeta.view(-1, *vjp_zeta.shape[2:])
            vjp_theta = self.compute_exact_vjp_theta(a_t, zeta_t, theta_final)

            s_t = s_t - self.solvers[0].eta * vjp_theta
            
            a_t = (1 - self.solvers[0].eta * self.solvers[0].tau) * a_t + self.solvers[0].tau * vjp_zeta

        for i in range(len(self.solvers)):
            self.solvers[i].reset_zetas()

        loss_surrogate = torch.sum(s_t * theta_final) 

        loss_surrogate.backward()
        self.optimizer.step()

        loss_follower = self.loss_follower(final_flows, theta_final)
        loss_leader = self.leader_objective(final_flows, theta_final)

        return loss_leader.item(), loss_follower.item()
