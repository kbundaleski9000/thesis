import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from leader.leadernet import GraphLeaderIncentiveNet, GraphLeaderIncentiveNetCNN, GraphLeaderIncentiveNetCNNGNN
from solver.solver import solve_multigroup

class GraphEdgeMFG_Trainer:
    def __init__(self, env, solvers, leader_lr=0.01, OMDsteps = 50, toll_scale=5.0, init_bias=-4.0):
        self.env = env
        self.solvers = solvers
        self.H = solvers[0].H
        self.initial_zetas = [s.zeta.clone() for s in solvers]

        # Initialize Leader Network mapping historical edge traffic flows
        self.leader_nets = GraphLeaderIncentiveNetCNNGNN(env.N, env.K, env.H, toll_scale=toll_scale,
                                                         init_bias=init_bias).to(env.device)
        self.optimizer = optim.Adam(self.leader_nets.parameters(), lr=leader_lr)
        self.OMDsteps = OMDsteps
        # adj is already {0, 1} -- no normalization needed.
        capacity = torch.zeros((self.env.N, self.env.N))
        edge_cost = torch.zeros((self.env.N, self.env.N))
        edge_cost[0, 1] = 6
        edge_cost[0, 2] = 4
        edge_cost[1, 0] = 6
        edge_cost[1, 5] = 5
        edge_cost[2, 0] = 4

        edge_cost[2, 3] = 4
        edge_cost[2, 11] = 4
        edge_cost[3, 2] = 4
        edge_cost[3, 4] = 2
        edge_cost[3, 10] = 6

        edge_cost[4, 3] = 2
        edge_cost[4, 5] = 4
        edge_cost[4, 8] = 5
        edge_cost[5, 1] = 5
        edge_cost[5, 4] = 4

        edge_cost[5, 7] = 2
        edge_cost[6, 7] = 3
        edge_cost[6, 17] = 2
        edge_cost[7, 5] = 2
        edge_cost[7, 6] = 3

        edge_cost[7, 8] = 10
        edge_cost[7, 15] = 5
        edge_cost[8, 4] = 5
        edge_cost[8, 7] = 10
        edge_cost[8, 9] = 3

        edge_cost[9, 8] = 3
        edge_cost[9, 10] = 5
        edge_cost[9, 14] = 6
        edge_cost[9, 15] = 4
        edge_cost[9, 16] = 8

        edge_cost[10, 3] = 6
        edge_cost[10, 9] = 5
        edge_cost[10, 11] = 6
        edge_cost[10, 13] = 4
        edge_cost[11, 2] = 4

        edge_cost[11, 10] = 6
        edge_cost[11, 12] = 3
        edge_cost[12, 11] = 3
        edge_cost[12, 23] = 4
        edge_cost[13, 10] = 4

        edge_cost[13, 14] = 5
        edge_cost[13, 22] = 4
        edge_cost[14, 9] = 6
        edge_cost[14, 13] = 5
        edge_cost[14, 18] = 3

        edge_cost[14, 21] = 3
        edge_cost[15, 7] = 5
        edge_cost[15, 9] = 4
        edge_cost[15, 16] = 2
        edge_cost[15, 17] = 3

        edge_cost[16, 9] = 8
        edge_cost[16, 15] = 2
        edge_cost[16, 18] = 2
        edge_cost[17, 6] = 2
        edge_cost[17, 15] = 3

        edge_cost[17, 19] = 4
        edge_cost[18, 14] = 3
        edge_cost[18, 16] = 2
        edge_cost[18, 19] = 4
        edge_cost[19, 17] = 4

        edge_cost[19, 18] = 4
        edge_cost[19, 20] = 6
        edge_cost[19, 21] = 5
        edge_cost[20, 19] = 6
        edge_cost[20, 21] = 2

        edge_cost[20, 23] = 3
        edge_cost[21, 14] = 3
        edge_cost[21, 19] = 5
        edge_cost[21, 20] = 2
        edge_cost[21, 22] = 4

        edge_cost[22, 13] = 4
        edge_cost[22, 21] = 4
        edge_cost[22, 23] = 2
        edge_cost[23, 12] = 4
        edge_cost[23, 20] = 3

        edge_cost[23, 22] = 2
        
        edge_cost.clamp_(min=0.0)  # No negative costs

        capacity[0, 1] = 0.071825
        capacity[0, 2] = 0.064901
        capacity[1, 0] = 0.071825
        capacity[1, 5] = 0.013750
        capacity[2, 0] = 0.064901

        capacity[2, 3] = 0.047450
        capacity[2, 11] = 0.064901
        capacity[3, 2] = 0.047450
        capacity[3, 4] = 0.049314
        capacity[3, 10] = 0.013613

        capacity[4, 3] = 0.049314
        capacity[4, 5] = 0.013722
        capacity[4, 8] = 0.027732
        capacity[5, 1] = 0.013750
        capacity[5, 4] = 0.013722

        capacity[5, 7] = 0.013585
        capacity[6, 7] = 0.021747
        capacity[6, 17] = 0.064901
        capacity[7, 5] = 0.013585
        capacity[7, 6] = 0.021747

        capacity[7, 8] = 0.014005
        capacity[7, 15] = 0.013993
        capacity[8, 4] = 0.027732
        capacity[8, 7] = 0.014005
        capacity[8, 9] = 0.038591

        capacity[9, 8] = 0.038591
        capacity[9, 10] = 0.027732
        capacity[9, 14] = 0.037471
        capacity[9, 15] = 0.013463
        capacity[9, 16] = 0.013848

        capacity[10, 3] = 0.013613
        capacity[10, 9] = 0.027732
        capacity[10, 11] = 0.013613
        capacity[10, 13] = 0.013523
        capacity[11, 2] = 0.064901

        capacity[11, 10] = 0.013613
        capacity[11, 12] = 0.071825
        capacity[12, 11] = 0.071825
        capacity[12, 23] = 0.014119
        capacity[13, 10] = 0.013523

        capacity[13, 14] = 0.014219
        capacity[13, 22] = 0.013657
        capacity[14, 9] = 0.037471
        capacity[14, 13] = 0.014219
        capacity[14, 18] = 0.040390

        capacity[14, 21] = 0.026620
        capacity[15, 7] = 0.013993
        capacity[15, 9] = 0.013463
        capacity[15, 16] = 0.014503
        capacity[15, 17] = 0.054575

        capacity[16, 9] = 0.013848
        capacity[16, 15] = 0.014503
        capacity[16, 18] = 0.013378
        capacity[17, 6] = 0.064901
        capacity[17, 15] = 0.054575

        capacity[17, 19] = 0.064901
        capacity[18, 14] = 0.040390
        capacity[18, 16] = 0.013378
        capacity[18, 19] = 0.013873
        capacity[19, 17] = 0.064901

        capacity[19, 18] = 0.013873
        capacity[19, 20] = 0.014032
        capacity[19, 21] = 0.014076
        capacity[20, 19] = 0.014032
        capacity[20, 21] = 0.014503

        capacity[20, 23] = 0.013548
        capacity[21, 14] = 0.026620
        capacity[21, 19] = 0.014076
        capacity[21, 20] = 0.014503
        capacity[21, 22] = 0.013866


        capacity[22, 13] = 0.013657
        capacity[22, 21] = 0.013866
        capacity[22, 23] = 0.014083
        capacity[23, 12] = 0.014119
        capacity[23, 20] = 0.013548

        capacity[23, 22] = 0.014083



        self.capacity = capacity
        self.edge_cost = edge_cost
    
    def _prepare_input(self, final_flows, W_cong_history):
        """
        Normalized version of _prepare_input. Each feature group is scaled to a
        consistent, well-behaved range using KNOWN theoretical bounds (not on-the-fly
        batch statistics, which would shift around as training progresses and make
        the leader's input distribution non-stationary on top of everything else
        already changing during training).
    
        Ranges used:
        - final_flows:      [0, total_mass]  -> normalize by total mass (usually 1.0)
        - W_cong_history:    [0, W_max]        -> normalize by W_max
        - edge_cost:         [0, edge_cost.max()] -> normalize by its own max (computed once)
        - adj:                already {0,1}     -> left as-is, no normalization needed
        """
        adj = self.env.A.detach()  # (N, N)
    
        total_mass = sum(g["mass"] for g in self.env.groups)
        final_flows_norm = final_flows 
    
        # W_max isn't currently stored on the trainer -- pass it in or store it at
        W_cong_norm = W_cong_history   # -> [0, 1]
    
        # edge_cost is fixed for the whole training run -- normalize by its own max,
        edge_cost_norm = self.edge_cost   # -> [0, 1]

        capacity_ = self.capacity
    
    
        features_final = torch.cat([
            W_cong_norm.flatten(),
            final_flows_norm.flatten(),
            edge_cost_norm.flatten(),
            adj.flatten(),
            capacity_.flatten()
        ], dim=0)
    
        return features_final

    def compute_social_loss(self, node_mass, W_cong_history):
        K, H, N = node_mass.shape
        total_social_loss = 0.0
        for h in range(H):
            for k in range(K):
                cost = self.env.groups[k]["mass"] - node_mass[k, h, self.env.groups[k]["sink"]]
                total_social_loss += cost
        return total_social_loss
    
    def congestion_loss(self, W_parts, edge_occ):
        cong, free, toll = W_parts[0], W_parts[1], W_parts[2]
        occ = edge_occ.sum(dim=(0, -1))                  # (H,N,N) true occupancy
        total = (cong + free + toll).clamp(min=1e-6)
        share = cong.clamp(min=0.0) / total
        adj = self.env.A.detach().unsqueeze(0)
        return (share * occ * adj).sum()
    
    def compute_vector_jacobian_product_zeta(self, a_t, zeta_t, k_group, theta_leader):
        """
        Computes the exact Vector-Jacobian Product (VJP): a_t * (dF / dzeta_t)
        where F(\theta, \zeta_t) is the Q-value output operator.
        """
        # 1. Ensure the history snapshot requires a gradient for this specific VJP tracking operation
        zeta_target = zeta_t[k_group].detach().clone().requires_grad_(True)
        policy_target = torch.zeros(self.env.K, self.env.H, self.env.N, self.env.N, device=self.env.device)
        
        # 2. Map zeta to policies via the correct group's Softmax operation
        for k in range(self.env.K):
            if k == k_group:
                policy_target[k] = self.solvers[k].get_policy(zeta_target)
            else:
                # For other groups, we can use their final zeta without gradient tracking
                policy_target[k] = self.solvers[k].get_policy(zeta_t[k].detach())
        
        # 3. Simulate forward passing the localized target policy and current leader rules
        flows_sim, final_flows_sim, _, W_cong_sim, W_parts = self.env.simulate_forward_with_policy(
            policy_sim=policy_target, 
            theta_leader=theta_leader
        )
        
        # 4. Compute the Q-values (this represents F(\theta, \zeta_t) in your algorithm)
        q_out = self.solvers[k_group].compute_q_values_with_waiting_time(
            W_cong_sim, W_max=100, theta_leader=theta_leader
        )
        
        # 5. Compute the Vector-Jacobian Product directly using PyTorch's autograd tool
        vjp = torch.autograd.grad(
            outputs=q_out,
            inputs=zeta_target,
            grad_outputs=a_t,
            retain_graph=True,
            create_graph=False
        )[0]
        
        return vjp
    
    def compute_loss_derivative_wrt_zeta(self, final_zeta, theta_leader_val):
        """
        Line 4 of Algorithm 1: dG/dzeta_T, for the full (K,H,N,N) tensor (K=1 for now).
        """
        zeta_target = final_zeta.detach().clone().requires_grad_(True)

        node_mass, edge_occ, final_flows, policies, W_cong_history, W_parts = self.env.simulate_forward_with_policy(
            zeta=zeta_target,
            theta_leader=theta_leader_val,
            W_max=100   # fix: was silently defaulting to 3
        )

        loss_G = self.compute_social_loss(node_mass, W_cong_history)  # use freshly computed W_cong, not stale arg
        grad_zeta = torch.autograd.grad(outputs=loss_G, inputs=zeta_target)[0]

        return grad_zeta.detach()   # shape (K,H,N,N)
    
    def compute_loss_derivative_wrt_theta_direct(self, final_zeta, theta_leader_val):
        """
        Line 4 of Algorithm 1 (the OTHER half): s_{T+1} = d_theta G(theta, zeta_{T+1}),
        holding zeta_{T+1} FIXED.

        This is NOT zero. compute_social_loss() itself doesn't take theta as an argument,
        but the final_flows fed into it comes from a fresh simulate_forward_with_policy
        call that USES theta_leader directly, inside its congestion formula. So theta has
        a genuine direct effect on G, separate from its indirect effect through the zeta
        trajectory (which the rest of the adjoint recursion below already accounts for).
        Previously this term was silently dropped by initializing s_adjoint to zeros.
        """
        zeta_fixed = final_zeta.detach()
        theta_target = theta_leader_val.detach().clone().requires_grad_(True)

        node_mass, edge_occ, final_flows, policies, W_cong_history, W_parts = self.env.simulate_forward_with_policy(
            zeta=zeta_fixed,
            theta_leader=theta_target,
            W_max=100
        )

        loss_G = self.compute_social_loss(node_mass, W_cong_history)
        if not loss_G.requires_grad:               # toll_in_travel_time=False: theta has no direct effect
            return torch.zeros_like(theta_target)
        grad_theta = torch.autograd.grad(outputs=loss_G, inputs=theta_target, allow_unused=True)[0]

        if grad_theta is None:                     # theta no longer touches physical dynamics
            grad_theta = torch.zeros_like(theta_target)

        return grad_theta.detach()   # shape (N, N)
    
    def compute_exact_vjp_zeta(self, a_t, zeta_t, theta_leader_val):
        zeta_target = zeta_t.detach().clone().requires_grad_(True)
        _, _, _, _, W_cong_sim, W_parts = self.env.simulate_forward_with_policy(
            zeta=zeta_target, theta_leader=theta_leader_val, W_max=100   # fix: defaulted to W_max=15
        )
        q_outputs = batched_compute_q_values(self.solvers, zeta_target, W_cong_sim, W_max=100, theta_leader=theta_leader_val)
        vjp = torch.autograd.grad(outputs=q_outputs, inputs=zeta_target, grad_outputs=a_t, retain_graph=False)[0]
        return vjp.detach()

    def compute_exact_vjp_theta(self, a_t, zeta_t, theta_leader):
        theta_target = theta_leader.detach().clone().requires_grad_(True)
        zeta_fixed = zeta_t.detach()
        _, _, _, _, W_cong_sim, W_parts = self.env.simulate_forward_with_policy(
            zeta=zeta_fixed, theta_leader=theta_target, W_max=100
        )
        q_outputs = batched_compute_q_values(self.solvers, zeta_fixed, W_cong_sim, W_max=100, theta_leader=theta_target)
        vjp = torch.autograd.grad(outputs=q_outputs, inputs=theta_target, grad_outputs=a_t, retain_graph=False)[0]
        return vjp.detach()
        

    def compute_exact_vjp_both(self, a_t, zeta_t, theta_leader):
        """a_t . dQ/dzeta and a_t . dQ/dtheta at (zeta_t, theta) in ONE forward + backward pass."""
        zeta_target = zeta_t.detach().clone().requires_grad_(True)
        theta_target = theta_leader.detach().clone().requires_grad_(True)
        _, _, _, _, W_cong_sim, _ = self.env.simulate_forward_with_policy(
            zeta=zeta_target, theta_leader=theta_target, W_max=100)
        q_outputs = batched_compute_q_values(self.solvers, zeta_target, W_cong_sim, W_max=100, theta_leader=theta_target)
        vjp_zeta, vjp_theta = torch.autograd.grad(outputs=q_outputs, inputs=(zeta_target, theta_target),
                                                  grad_outputs=a_t, allow_unused=True)
        if vjp_theta is None:
            vjp_theta = torch.zeros_like(theta_target)
        return vjp_zeta.detach(), vjp_theta.detach()

    def amid_gradient(self, zeta_history, theta_leader, T_steps):
        """
        dG/dtheta for zeta_{t+1} = (1 - eta*tau) zeta_t + eta Q(zeta_t, theta), G = social loss at zeta_T.
        zeta_history[t] holds zeta_{t+1} (after update t); zeta_0 = self.initial_zetas (train_step resets to it).
        The VJPs are taken at the PRE-update iterate zeta_t (fix: was zeta_history[t] = zeta_{t+1}).
        """
        s_adjoint = self.compute_loss_derivative_wrt_theta_direct(zeta_history[T_steps - 1], theta_leader)
        a_adjoint = self.compute_loss_derivative_wrt_zeta(zeta_history[T_steps - 1], theta_leader)
        eta = self.solvers[0].eta
        tau = self.solvers[0].tau
        zeta_0 = torch.stack(self.initial_zetas, dim=0)
        for t in reversed(range(T_steps)):
            zetas_t = zeta_history[t - 1] if t > 0 else zeta_0
            vjp_zeta, vjp_theta = self.compute_exact_vjp_both(a_adjoint, zetas_t, theta_leader)
            s_adjoint = s_adjoint + eta * vjp_theta
            a_adjoint = (1 - eta * tau) * a_adjoint + eta * vjp_zeta
        return s_adjoint

    def train_step(self, final_flows, W_cong_history, iteration):
        self.optimizer.zero_grad()

        if iteration == 1:
            final_flows = torch.zeros((self.env.H, self.env.N), device=self.env.device)
            base_cong = torch.zeros((self.env.H, self.env.N, self.env.N), device=self.env.device)
            inp = self._prepare_input(final_flows, base_cong)
            theta_leader = self.leader_nets(final_flows, W_cong_history, self.edge_cost, self.env.A)
        else:
            inp = self._prepare_input(final_flows, W_cong_history)
            theta_leader = self.leader_nets(final_flows, W_cong_history, self.edge_cost, self.env.A)

        for solver, z0 in zip(self.solvers, self.initial_zetas):
            solver.zeta = z0.clone()

        T_steps = self.OMDsteps
        
        with torch.no_grad():
            node_mass_new, edge_occ_new, final_flows_new, policies_new, W_cong_history_new, zeta_history, W_parts = solve_multigroup(
                self.env, self.solvers, T=T_steps, W_max=100, theta_leader=theta_leader.detach().clone(),
                edge_cost=self.edge_cost
            )

        print(zeta_history.shape)

        
        for i in range(len(self.solvers)):
            exploitability, V_best, V_pi = self.solvers[i].compute_exploitability(W_cong_history_new, W_max=100, theta_leader=theta_leader.detach().clone())
            print(f"Exploitability: {exploitability}")

        social_loss = self.compute_social_loss(node_mass_new, W_cong_history_new)
        congestion_loss = self.congestion_loss(W_parts=W_parts, edge_occ=edge_occ_new)

        adj = self.env.A.detach().unsqueeze(0)
        occ = edge_occ_new.sum(dim=(0, -1))
        tot = W_cong_history_new.clamp(min=1e-6)
        parts = [( (W_parts[i]/tot) * occ * adj).sum() for i in range(3)]
        print(parts, sum(parts), occ.sum(), social_loss)

        s_adjoint = self.amid_gradient(zeta_history, theta_leader.detach(), T_steps)

        loss_surrogate = torch.sum(theta_leader * s_adjoint.detach())
        loss_surrogate.backward()

        torch.nn.utils.clip_grad_norm_(self.leader_nets.parameters(), max_norm=1.0)
        self.optimizer.step()

        theta_leader_out = theta_leader.detach()

        return social_loss, final_flows_new, W_cong_history_new, theta_leader_out, congestion_loss



def batched_compute_q_values(solvers, zeta_stack, W_cong_history, W_max, theta_leader):
    """
    Fully differentiable, vectorized-across-K replacement for:
        q_outputs = []
        for k in range(K):
            q_k = solvers[k].compute_q_values_with_waiting_time(W_cong_history, W_max, theta_leader)
            q_outputs.append(q_k)
        q_outputs = torch.stack(q_outputs, dim=0)

    Takes zeta_stack EXPLICITLY (K,H,N,N) instead of reading solver.zeta, since
    compute_exact_vjp_zeta/theta need to differentiate w.r.t. a fresh zeta_target/
    theta_target leaf, not the solvers' own stored zeta. theta_leader is shared
    across all K groups (a single (N,N) tensor), matching the actual call sites.

    Fully autograd-compatible: no .detach()/.item() calls, so
    torch.autograd.grad(outputs=..., inputs=zeta_stack or theta_leader, ...)
    works correctly through this.
    """
    K = len(solvers)
    N = solvers[0].N
    H = solvers[0].H
    device = solvers[0].device
    adj = solvers[0]._adj_bool

    arrived_cost_vec = torch.full((K, N), -1.0, device=device)
    sinks = torch.zeros(K, dtype=torch.long, device=device)
    for k, solver in enumerate(solvers):
        sink_k = solver.env.groups[solver.k]["sink"]
        arrived_cost_vec[k, sink_k] = 0.0
        sinks[k] = sink_k

    valid_mask = adj.unsqueeze(0).expand(K, -1, -1).clone()
    for k in range(K):
        valid_mask[k, sinks[k], :] = False

    has_neighbors = adj.any(dim=1)

    def get_policy_batched(zeta):
        mask = torch.where(
            adj.unsqueeze(0).unsqueeze(0).expand(K, H, -1, -1),
            zeta, torch.full_like(zeta, -1e6)
        )
        policy = F.softmax(mask, dim=-1)
        policy = torch.where(has_neighbors.view(1, 1, -1, 1), policy, torch.zeros_like(policy))
        return policy

    transit_cost = -1.0
    V_list = [torch.zeros((K, N, W_max + 1), device=device),
              torch.zeros((K, N, W_max + 1), device=device)]
    Q_list = []

    for h in reversed(range(H)):
        V_next = V_list[-1]
        v_waiting = transit_cost + V_next[:, :, :W_max]

        delay = W_cong_history[h]  # (N,N), shared across groups
        delay_floor = torch.clamp(torch.floor(delay).long(), 0, W_max)
        delay_ceil = torch.clamp(torch.ceil(delay).long(), 0, W_max)
        weight_ceil = delay - delay_floor.float()
        weight_floor = 1.0 - weight_ceil

        df_k = delay_floor.unsqueeze(0).expand(K, -1, -1)
        dc_k = delay_ceil.unsqueeze(0).expand(K, -1, -1)

        Vk_exp = V_next.unsqueeze(1).expand(K, N, N, W_max + 1)
        future_floor = torch.gather(Vk_exp, 3, df_k.unsqueeze(-1)).squeeze(-1)
        future_ceil = torch.gather(Vk_exp, 3, dc_k.unsqueeze(-1)).squeeze(-1)
        future_val = weight_floor.unsqueeze(0) * future_floor + weight_ceil.unsqueeze(0) * future_ceil

        # theta_leader is a SHARED (N,N) tensor across all K groups
        q_actions_full = arrived_cost_vec.unsqueeze(2) - theta_leader.unsqueeze(0) + future_val
        q_actions = torch.where(valid_mask, q_actions_full, torch.full_like(q_actions_full, -1e6))
        q_safe = torch.where((q_actions <= -1e6/2), torch.zeros_like(q_actions), q_actions)

        pi_full = get_policy_batched(zeta_stack)[:, h, :, :]
        log_pi = torch.where(pi_full > 0, torch.log(pi_full.clamp(min=1e-10)), torch.zeros_like(pi_full))
        entropy = -(pi_full * log_pi).sum(dim=2)
        taus = torch.tensor([s.tau for s in solvers], device=device).view(K, 1)
        v_choice = (pi_full * q_safe).sum(dim=2) + taus * entropy

        # avoid in-place indexed assignment on a tensor that may require grad --
        # build sink mask and use torch.where instead of v_choice[k, sinks[k]] = 0.0
        is_sink_node = torch.zeros((K, N), dtype=torch.bool, device=device)
        for k in range(K):
            is_sink_node[k, sinks[k]] = True
        v_choice = torch.where(is_sink_node, torch.zeros_like(v_choice), v_choice)

        V_current = torch.cat([v_choice.unsqueeze(-1), v_waiting], dim=-1)
        q_actions_clean = torch.where((q_actions <= -1e6/2), torch.zeros_like(q_actions), q_actions)

        V_list.append(V_current)
        Q_list.append(q_actions_clean)

    Q_list.reverse()
    return torch.stack(Q_list, dim=1)  # (K, H, N, N)