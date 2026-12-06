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
    
    # ── AMID ───────────────────────────────────────────────────
    # all_zetas from solve_multigroup has shape (K, T+1, H, rows, cols, A):
    # one row per group, so all_zetas[:, t] are the joint logits of all groups at step t.

    def compute_loss_derivative_wrt_zeta(self, zeta, theta_leader):
        """
        Terminal co-state dJ/dzeta at the final joint logits zeta: (K, H, rows, cols, A).
        """
        zeta_final = zeta.detach().clone().requires_grad_(True)

        policies = [s.get_policy(zeta_final[k]) for k, s in enumerate(self.solvers)]
        flows    = [s.compute_population_flow(policies[k])
                    for k, s in enumerate(self.solvers)]
        final_flows = torch.stack(flows).sum(dim=0)

        loss = self.leader_objective(final_flows, theta_leader)
        grad_zeta = torch.autograd.grad(outputs=loss, inputs=zeta_final)[0]
        return grad_zeta

    def compute_loss_derivative_wrt_theta(self, final_flows, theta_leader):
        """
        Direct term dJ/dtheta (the leader objective uses theta directly).
        """
        theta_leader_final = theta_leader.detach().clone().requires_grad_(True)

        loss = self.leader_objective(final_flows.detach(), theta_leader_final)
        grad_theta = torch.autograd.grad(outputs=loss, inputs=theta_leader_final,
                                         allow_unused=True)[0]
        if grad_theta is None:
            grad_theta = torch.zeros_like(theta_leader_final)
        return grad_theta

    def compute_exact_vjp(self, a_t, zeta, theta_leader):
        """
        Both vector-Jacobian products of one OMD step, in one backward pass:
            a_t * dQ/dzeta   and   a_t * dQ/dtheta
        zeta and a_t: (K, H, rows, cols, A)
        """
        zeta_final = zeta.detach().clone().requires_grad_(True)
        theta_leader_final = theta_leader.detach().clone().requires_grad_(True)

        policies = [s.get_policy(zeta_final[k]) for k, s in enumerate(self.solvers)]
        flows    = [s.compute_population_flow(policies[k])
                    for k, s in enumerate(self.solvers)]
        L_total = torch.stack(flows).sum(dim=0)   # (H, rows, cols)

        q_outputs = torch.stack([
            solver.compute_q_values(flows[k], L_total, policies[k], theta_leader_final[k])
            for k, solver in enumerate(self.solvers)
        ], dim=0)                                 # (K, H, rows, cols, A), same shape as zeta

        vjp_zeta, vjp_theta = torch.autograd.grad(
            outputs=q_outputs,
            inputs=(zeta_final, theta_leader_final),
            grad_outputs=a_t,
        )
        return vjp_zeta.detach(), vjp_theta.detach()

    def amid_gradient(self, all_zetas, final_flows, theta_leader):
        """
        AMID gradient dJ/dtheta from the stored OMD iterates.
        all_zetas: (K, T+1, H, rows, cols, A)
        """
        eta = self.solvers[0].eta
        tau = self.solvers[0].tau
        T   = all_zetas.shape[1] - 1

        s_t = self.compute_loss_derivative_wrt_theta(final_flows, theta_leader)  # direct term
        a_t = self.compute_loss_derivative_wrt_zeta(all_zetas[:, T], theta_leader)  # co-state at T

        for t in reversed(range(T)):
            vjp_zeta, vjp_theta = self.compute_exact_vjp(a_t, all_zetas[:, t], theta_leader)
            s_t = s_t + eta * vjp_theta                      # uses a_t = lambda^(t+1)
            a_t = (1 - eta * tau) * a_t + eta * vjp_zeta     # eta, not tau

        return s_t

    def check_amid_gradient(self, T_check=10):
        """
        Compare AMID with plain backprop through T_check OMD steps.
        Expect a relative error of about 1e-5 or smaller.
        """
        S = self.solvers[0]
        eta, tau = S.eta, S.tau
        with torch.no_grad():
            theta = self.leader_nets(self._prepare_input()) + self.base_thetas
        th = theta.clone().requires_grad_(True)

        z = torch.zeros((len(self.solvers),) + tuple(S.zeta.shape[1:]), device=self.env.device)
        zs = [z]
        for _ in range(T_check):
            policies = [s.get_policy(z[k]) for k, s in enumerate(self.solvers)]
            flows    = [s.compute_population_flow(policies[k]) for k, s in enumerate(self.solvers)]
            L_total  = torch.stack(flows).sum(dim=0)
            q = torch.stack([s.compute_q_values(flows[k], L_total, policies[k], th[k])
                             for k, s in enumerate(self.solvers)], dim=0)
            z = (1 - eta * tau) * z + eta * q
            zs.append(z.detach())

        policies = [s.get_policy(z[k]) for k, s in enumerate(self.solvers)]
        final_flows = torch.stack([s.compute_population_flow(policies[k])
                                   for k, s in enumerate(self.solvers)]).sum(dim=0)
        g_naive = torch.autograd.grad(self.leader_objective(final_flows, th), th)[0]

        g_amid = self.amid_gradient(torch.stack(zs, dim=1), final_flows, theta)
        rel = (g_amid - g_naive).norm() / (g_naive.norm() + 1e-12)
        print(f"AMID vs backprop, relative error: {rel.item():.2e}")
        return rel.item()

    # ── single training step ───────────────────────────────────
    def train_step(self):
        self.optimizer.zero_grad()

        inp = self._prepare_input()
        theta_leader = self.leader_nets(inp)
        theta_final  = theta_leader + self.base_thetas   # (K, rows, cols)
        theta_d      = theta_final.detach()

        # Forward OMD without a graph: AMID only needs the stored iterates
        with torch.no_grad():
            policies, flows, final_flows, all_zetas = solve_multigroup(self.solvers, theta_d)

        exp = compute_exploitability_multigroup(
            self.solvers, policies, flows, self.base_thetas
        )
        print("exploitability:", exp)

        s_t = self.amid_gradient(all_zetas, final_flows, theta_d)

        for i in range(len(self.solvers)):
            self.solvers[i].reset_zetas()

        # Surrogate: its gradient w.r.t. theta_final is exactly s_t
        loss_surrogate = torch.sum(s_t * theta_final)
        loss_surrogate.backward()
        self.optimizer.step()

        with torch.no_grad():
            loss_follower = self.loss_follower(final_flows, theta_d)
            loss_leader   = self.leader_objective(final_flows, theta_d)

        return loss_leader.item(), loss_follower.item()