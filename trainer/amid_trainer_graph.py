import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from leader.leadernet import GraphLeaderIncentiveNet, LeaderIncentiveNet
from solver.solver import PMFG_OMD_Solver_MultiGroup, solve_multigroup


class GraphEdgeMFG_Trainer:
    def __init__(self, env, solvers, leader_lr=0.01, include_tolls_in_loss=True, leader_init_bias=None):
        self.env = env
        self.solvers = solvers
        # False: the leader minimises travel cost only and tolls are transfers, as in AMID
        # (theta enters only the followers' reward). True: tolls paid also count (old behaviour).
        self.include_tolls_in_loss = include_tolls_in_loss

        # Initialize the Edge Leader Network
        self.leader_nets = GraphLeaderIncentiveNet(env.N, env.K, init_bias=leader_init_bias).to(env.device)
        self.optimizer = optim.Adam(self.leader_nets.parameters(), lr=leader_lr)
        
        # Precompute base theta as an edge matrix layout: (K, N, 1) -> expands to (K, N, N)
        self.base_thetas = torch.zeros((self.env.K, self.env.N, self.env.N), dtype=torch.float32, device=env.device)
        self.base_thetas[0,1,3] = -1.1250
        self.base_thetas[0,0,2] = -1.1250

        for k in range(self.env.K):
            sink_idx = self.env.groups[k]["sink"]
            self.base_thetas[k, sink_idx, sink_idx] = 0.0  # No congestion cost at the sink

    def _prepare_input(self, E_total_edges):
        """Construct structural feature blocks for graph nodes."""
        N, K = self.env.N, self.env.K

        features = torch.zeros((self.env.K, 2, self.env.N, self.env.N), dtype=torch.float32, device=self.env.device)

        for k in range(K):
            adj = self.env.M
            norm_dist = self.base_thetas[k] / self.env.N
            features[k, 0, :,:] = norm_dist
            features[k, 1, :,:] = adj

        # accept a numpy array too (e.g. after a plotting cell); .view(-1) on numpy means a dtype cast
        E_total_edges = torch.as_tensor(E_total_edges, dtype=torch.float32, device=self.env.device)
        E_total_edges_flat = E_total_edges.reshape(-1)  # (H, N, N)
        features_flat = features.view(-1)  # Shape: (K * 2 * N * N)

        features_final = torch.cat([features_flat, E_total_edges_flat], dim=0)

        return features_final

    def compute_social_loss(self, flows, policies, theta_leader):
        """Calculates systemic social reward using link-level traffic contraction."""
        # base_thetas (K, N, N) + theta_leader[0] (N, N): the same edge reward the followers see
        return self._social_loss(flows, policies, self.base_thetas + theta_leader[0])

    def _social_loss(self, flows, policies, theta_final):
        """
        Leader objective as a function of the full edge reward theta_final = base_thetas + theta_leader, (K, N, N).
        R_goal and the step cost are follower-side only, so they are not part of this cost.
        With include_tolls_in_loss=False only base_thetas (the real edge costs) are charged, so theta
        reaches the loss only through the followers' response.
        """
        if not self.include_tolls_in_loss:
            theta_final = self.base_thetas
        total_social_reward = 0.0

        # Compute total edge traffic across all groups for each time step.
        edge_flows = [flow.unsqueeze(-1) * policy for flow, policy in zip(flows, policies)]
        E_total_edges = torch.stack(edge_flows).sum(dim=0)  # (H, N, N)

        for k in range(self.env.K):
            flow_k = flows[k]        # (H, N)
            policy_k = policies[k]  # (H, N, N)
            E_cong = self.solvers[k].congestion_traffic(E_total_edges)  # same congestion model as the followers

            for h in range(self.solvers[k].H):
                # 1. Compute this group's specific link utilization matrix
                E_kh = flow_k[h].unsqueeze(-1) * policy_k[h]  # Shape: (N, N)

                # 2. Use the true total edge utilization across all groups
                E_total_h = E_cong[h]

                E_total_final = torch.zeros_like(E_total_h)
                E_total_final[0,1] = E_total_h[0,1]
                E_total_final[2,3] = E_total_h[2,3]

                # 3. Aggregate Edge Reward Matrix
                reward_matrix = -self.solvers[k].alpha * E_total_final + theta_final[k]
                reward_matrix[self.env.groups[k]["sink"], self.env.groups[k]["sink"]] = 0.0  # No congestion cost at the sink

                # 4. Perform matrix dot product contraction
                step_reward = torch.sum(E_kh * reward_matrix)
                total_social_reward += step_reward

        return -total_social_reward

    # ── AMID ───────────────────────────────────────────────────
    # all_zetas from solve_multigroup(..., return_zetas=True) has shape (K, T+1, H, N, N):
    # all_zetas[:, t] are the joint logits of all groups at OMD step t.
    # OMD step:  zeta_{t+1} = (1 - eta*tau) * zeta_t + eta * Q(zeta_t, theta)
    # Leader:    J(zeta_T, theta) = _social_loss at the final policies

    def _rollout(self, zeta):
        """Policies and flows of all groups from joint logits zeta: (K, H, N, N)."""
        policies = [s.get_policy(zeta[k]) for k, s in enumerate(self.solvers)]
        flows    = [s.compute_population_flow(policies[k]) for k, s in enumerate(self.solvers)]
        return policies, flows

    def compute_loss_derivative_wrt_zeta(self, zeta, theta_final):
        """Terminal co-state dJ/dzeta_T, shape (K, H, N, N)."""
        zeta_T = zeta.detach().clone().requires_grad_(True)
        policies, flows = self._rollout(zeta_T)
        loss = self._social_loss(flows, policies, theta_final.detach())
        return torch.autograd.grad(loss, zeta_T)[0]

    def compute_loss_derivative_wrt_theta(self, zeta, theta_final):
        """Direct term dJ/dtheta at fixed zeta_T (the social loss uses theta directly)."""
        th = theta_final.detach().clone().requires_grad_(True)
        with torch.no_grad():
            policies, flows = self._rollout(zeta)
        loss = self._social_loss(flows, policies, th)
        if not loss.requires_grad:          # include_tolls_in_loss=False: no direct term
            return torch.zeros_like(th)
        grad_theta = torch.autograd.grad(loss, th, allow_unused=True)[0]
        return torch.zeros_like(th) if grad_theta is None else grad_theta

    def compute_exact_vjp(self, a_t, zeta, theta_final):
        """
        Both vector-Jacobian products of one OMD step, in one backward pass:
            a_t * dQ/dzeta   and   a_t * dQ/dtheta
        zeta and a_t: (K, H, N, N), theta_final: (K, N, N)
        """
        zeta_t = zeta.detach().clone().requires_grad_(True)
        th     = theta_final.detach().clone().requires_grad_(True)

        policies, flows = self._rollout(zeta_t)
        # Same coupling as solve_multigroup: edge traffic of all groups at step t
        E_total = torch.stack([s.compute_edge_traffic(policies[k], flows[k])
                               for k, s in enumerate(self.solvers)]).sum(dim=0)   # (H, N, N)

        q_outputs = torch.stack([
            s.compute_q_values(flows[k], E_total, policies[k], th[k])
            for k, s in enumerate(self.solvers)
        ], dim=0)                                                                 # (K, H, N, N)

        vjp_zeta, vjp_theta = torch.autograd.grad(
            outputs=q_outputs, inputs=(zeta_t, th), grad_outputs=a_t
        )
        return vjp_zeta.detach(), vjp_theta.detach()

    def amid_gradient(self, all_zetas, theta_final):
        """
        AMID gradient dJ/dtheta_final from the stored OMD iterates.
        all_zetas: (K, T+1, H, N, N), theta_final: (K, N, N)
        """
        eta = self.solvers[0].eta
        tau = self.solvers[0].tau
        T   = all_zetas.shape[1] - 1

        s_t = self.compute_loss_derivative_wrt_theta(all_zetas[:, T], theta_final)  # direct term
        a_t = self.compute_loss_derivative_wrt_zeta(all_zetas[:, T], theta_final)   # co-state at T

        for t in reversed(range(T)):
            vjp_zeta, vjp_theta = self.compute_exact_vjp(a_t, all_zetas[:, t], theta_final)
            s_t = s_t + eta * vjp_theta                    # uses a_t = lambda^(t+1)
            a_t = (1 - eta * tau) * a_t + eta * vjp_zeta

            if not torch.isfinite(a_t).all():
                print(f"[AMID] non-finite co-state at t={t}, |a|max before = {vjp_zeta.abs().max().item():.3e}")
                break

        return s_t

    def check_amid_gradient(self, E_total_edges, T_check=None):
        """
        Compare AMID with plain backprop through T_check OMD steps from the current warm start.
        Expect a relative error of about 1e-5 or smaller. Solver zetas are restored afterwards.
        """
        T_check = T_check or self.solvers[0].T
        zeta_start = [s.zeta.detach().clone() for s in self.solvers]

        with torch.no_grad():
            theta = self.base_thetas + self.leader_nets(self._prepare_input(E_total_edges))
        th = theta.clone().requires_grad_(True)

        # Backprop through the real solve_multigroup
        policies, flows, _, all_zetas = solve_multigroup(
            self.solvers, th, number_epochs=T_check, return_zetas=True, verbose=False)
        g_naive = torch.autograd.grad(self._social_loss(flows, policies, th), th)[0]

        g_amid = self.amid_gradient(all_zetas, theta)
        rel = (g_amid - g_naive).norm() / (g_naive.norm() + 1e-12)
        print(f"AMID vs backprop (T={T_check}), relative error: {rel.item():.2e}  |grad| = {g_naive.norm().item():.3e}")

        for s, z in zip(self.solvers, zeta_start):
            s.zeta = z
        return rel.item(), g_amid, g_naive

    def arrival_report(self, policies, flows):
        """Fraction of each group's mass that reached its sink within H, and arrivals per step."""
        out = {}
        for k, s in enumerate(self.solvers):
            arr = s.arrival_profile(policies[k], flows[k]).detach()
            out[k] = {"fraction_arrived": arr.sum().item() / s.group.get("mass", 1.0),
                      "arrivals_per_step": arr.cpu().numpy()}
        return out

    # ── single training step (AMID) ────────────────────────────
    def train_step(self, E_total_edges):
        self.optimizer.zero_grad()

        inp = self._prepare_input(E_total_edges)
        theta_leader = self.leader_nets(inp)            # (1, N, N)
        theta_final  = self.base_thetas + theta_leader  # (K, N, N)
        theta_d      = theta_final.detach()

        # Forward OMD without a graph: AMID only needs the stored iterates
        with torch.no_grad():
            policies, flows, final_flows, all_zetas = solve_multigroup(
                self.solvers, theta_d, number_epochs=self.solvers[0].T,
                return_zetas=True, verbose=False)

        s_t = self.amid_gradient(all_zetas, theta_d)   # dJ/dtheta_final

        # Surrogate: its gradient w.r.t. theta_final is exactly s_t
        loss_surrogate = torch.sum(s_t * theta_final)
        loss_surrogate.backward()
        self.optimizer.step()

        with torch.no_grad():
            loss = self._social_loss(flows, policies, theta_d)

        self.last_policies, self.last_flows = policies, flows
        return loss.item(), E_total_edges.detach()

    # ── old step: backprop through all T OMD iterations (kept for comparison) ──
    def train_step_backprop(self, E_total_edges):
        self.optimizer.zero_grad()

        inp = self._prepare_input(E_total_edges)
        theta_leader = self.leader_nets(inp)  # Shape: (K, N, N)

        # Broadcast alignment with the base static matrices
        theta_final = self.base_thetas + theta_leader  # Shape: (K, N, N)

        # solve_multigroup structure stays identical; handles N x N strategy spaces naturally
        policies, flows, final_flows = solve_multigroup(self.solvers, theta_final)

        loss = self.compute_social_loss(flows, policies, theta_leader)
        loss.backward()
        self.optimizer.step()
        return loss.item(), E_total_edges.detach()