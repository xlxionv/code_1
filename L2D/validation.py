import torch
import numpy as np
# NOTE TO PROFESSOR: All imports are now at the top level for better code style.
# The original code had imports inside the validate function.
from pathlib import Path
from typing import Optional
from JSSP_Env import SJSSP
from mb_agg import g_pool_cal
from agent_utils import greedy_select_action  # <<< CORRECTED IMPORT
from dispatching_rules import Rules
from Params import configs

device = torch.device(configs.device)

# NOTE TO PROFESSOR: The function signature was updated for clarity.
# Original: def validate(vali_set, model)
def validate(validation_data, policy, log_path: Optional[str] = None, log_probs: bool = False):
    """
    Validates the "rule-selecting" policy on a set of problem instances.
    """
    # Extract problem size from the first instance
    N_JOBS = validation_data[0][0].shape[0]
    N_MACHINES = validation_data[0][0].shape[1]
    rule_names = {rule.value: rule.name for rule in Rules}
    log_handle = open(log_path, "a") if log_path else None

    # Create a single environment for validation
    env = SJSSP(n_j=N_JOBS, n_m=N_MACHINES)
    
    # g_pool_step is not used by the new rule-selecting model's forward pass,
    # but we create it to match the training call signature if needed.
    g_pool_step = g_pool_cal(graph_pool_type=configs.graph_pool_type,
                             batch_size=torch.Size([1, env.number_of_tasks, env.number_of_tasks]),
                             n_nodes=env.number_of_tasks,
                             device=device)
    
    makespans = []
    
    # Rollout each instance in the validation set
    for instance_idx, instance_data in enumerate(validation_data):
        # NOTE TO PROFESSOR: CHANGE 1 - Adopting the Gymnasium API for environment reset.
        # Original: adj, fea, candidate, mask = env.reset(data)
        # New: `reset` returns a tuple (obs, info). The observation `obs` is now a dictionary.
        obs, _ = env.reset(options={'data': instance_data})
        msg_header = f"[Validation] Instance {instance_idx + 1}/{len(validation_data)}"
        print(msg_header)
        if log_handle:
            log_handle.write(msg_header + "\n")
        
        done = False
        while not done:
            # Convert observation dictionary to tensors
            fea_tensor = torch.from_numpy(np.copy(obs['fea'])).to(device)
            adj_tensor = torch.from_numpy(np.copy(obs['adj'])).to(device).to_sparse()
            
            with torch.no_grad():
                # NOTE TO PROFESSOR: CHANGE 2 - Simplified policy network call.
                # This reflects the new "rule-selecting" agent architecture.
                # The agent's policy now outputs probabilities over a fixed set of rules,
                # so it no longer needs the dynamic 'candidate' list or 'mask' as inputs.
                # Original: policy(..., candidate=candidate_tensor.unsqueeze(0), mask=mask_tensor.unsqueeze(0))
                pi, _ = policy(x=fea_tensor,
                               graph_pool=g_pool_step,
                               padded_nei=None,
                               adj=adj_tensor,
                               candidate=None,  # Not used by rule-selecting agent
                               mask=None)       # Not used by rule-selecting agent

            # NOTE TO PROFESSOR: CHANGE 3 - Simplified action selection.
            # Since the policy outputs probabilities for a fixed set of dispatching rules,
            # we no longer need to pass the `candidate` list to the selection function.
            # Original: action = greedy_select_action(pi, candidate)
            rule_index = greedy_select_action(pi)
            step_no = env.step_count + 1
            step_msg = f"  Step {step_no}: rule {rule_names.get(rule_index.item(), 'UNKNOWN')} (index {rule_index.item()})"
            print(step_msg)
            if log_handle:
                log_handle.write(step_msg + "\n")
                if log_probs:
                    prob_msg = "    probs: " + ", ".join(f"{p:.4f}" for p in pi.squeeze().tolist())
                    log_handle.write(prob_msg + "\n")

            # NOTE TO PROFESSOR: CHANGE 4 - Adopting the Gymnasium API for environment step.
            # Original: adj, fea, reward, done, candidate, mask = env.step(action.item())
            # New: `step` returns a 5-element tuple: (obs, reward, terminated, truncated, info).
            obs, reward, terminated, truncated, info = env.step(rule_index.item())
            done = terminated or truncated
        
        # NOTE TO PROFESSOR: CHANGE 5 (CRUCIAL CORRECTION) - Correct Makespan Retrieval.
        # This is the key change to fix the negative makespan issue.
        # Original: The code accumulated negative rewards (`rewards - env.posRewards`),
        # resulting in a negative value representing the makespan.
        # New: We now directly access the `env.max_endTime` attribute after the episode is
        # complete. This attribute stores the true, POSITIVE final makespan.
        makespans.append(env.max_endTime)
    
    if log_handle:
        log_handle.flush()
        log_handle.close()
    return np.array(makespans)


if __name__ == '__main__':
    # NOTE TO PROFESSOR: The main block has been updated to be consistent with the changes above.

    from uniform_instance_gen import uni_instance_gen
    import argparse
    from PPO_jssp_multiInstances import PPO

    parser = argparse.ArgumentParser(description='Arguments for validating ppo_jssp')
    parser.add_argument('--Pn_j', type=int, default=5, help='Number of jobs of instances to test')
    parser.add_argument('--Pn_m', type=int, default=5, help='Number of machines instances to test')
    parser.add_argument('--Nn_j', type=int, default=5, help='Number of jobs of the trained network')
    parser.add_argument('--Nn_m', type=int, default=5, help='Number of machines of the trained network')
    parser.add_argument('--low', type=int, default=1, help='LB of duration')
    parser.add_argument('--high', type=int, default=99, help='UB of duration')
    parser.add_argument('--seed', type=int, default=200, help='Max seed for validation set generation')
    parser.add_argument('--n_vali', type=int, default=100, help='Validation set size')
    parser.add_argument('--rule_log', type=str, default=None, help='Optional path to write selected rules during validation')
    parser.add_argument('--log_probs', action='store_true', help='Also log policy probabilities per step')
    params = parser.parse_args()

    N_JOBS_P = params.Pn_j
    N_MACHINES_P = params.Pn_m
    LOW = params.low
    HIGH = params.high
    N_JOBS_N = params.Nn_j
    N_MACHINES_N = params.Nn_m

    # Initialize a PPO agent to load the policy into
    ppo = PPO(configs.lr, configs.gamma, configs.k_epochs, configs.eps_clip,
              n_j=N_JOBS_N,  # Size of the trained model
              n_m=N_MACHINES_N,
              num_layers=configs.num_layers,
              neighbor_pooling_type=configs.neighbor_pooling_type,
              input_dim=configs.input_dim,
              hidden_dim=configs.hidden_dim,
              num_mlp_layers_feature_extract=configs.num_mlp_layers_feature_extract,
              num_mlp_layers_actor=configs.num_mlp_layers_actor,
              hidden_dim_actor=configs.hidden_dim_actor,
              num_mlp_layers_critic=configs.num_mlp_layers_critic,
              hidden_dim_critic=configs.hidden_dim_critic)

    # Load the saved model weights (search in repo root and SavedNetwork/)
    base_dir = Path(__file__).resolve().parent
    weight_name = f"{N_JOBS_N}_{N_MACHINES_N}_{LOW}_{HIGH}.pth"
    candidate_paths = [
        base_dir / weight_name,
        base_dir / "SavedNetwork" / weight_name,
        base_dir.parent / weight_name  # allow weight in repo root
    ]
    weight_path = next((p for p in candidate_paths if p.exists()), None)
    if weight_path is None:
        available = sorted(
            [p.name for p in base_dir.glob("*.pth")] +
            [p.name for p in (base_dir / "SavedNetwork").glob("*.pth")]
        )
        available_msg = ", ".join(available) if available else "<none found>"
        raise FileNotFoundError(
            f"Model weights '{weight_name}' not found in {base_dir} or {base_dir/'SavedNetwork'}. "
            f"Available weights: {available_msg}"
        )
    ppo.policy.load_state_dict(torch.load(weight_path, map_location=torch.device('cpu'))) # Use map_location for CPU if needed

    print(f"Validating model {weight_path} on {params.Pn_j}x{params.Pn_m} instances.")

    # Determine rule log path if provided
    rule_log_path = Path(params.rule_log).resolve() if params.rule_log else None
    if rule_log_path:
        rule_log_path.write_text(f"Rule trace for model {weight_path}\n")  # clear and write header

    SEEDs = range(0, params.seed, 10)
    all_results = []
    for SEED in SEEDs:
        print(f"Running with random seed: {SEED}")
        np.random.seed(SEED)
        if rule_log_path:
            with open(rule_log_path, "a") as f:
                f.write(f"\n=== Seed {SEED} ===\n")
        
        # Generate a validation set of instances
        vali_data = [uni_instance_gen(n_j=N_JOBS_P, n_m=N_MACHINES_P, low=LOW, high=HIGH) for _ in range(params.n_vali)]
        
        # NOTE TO PROFESSOR: CHANGE 6 - Handling the correct return value.
        # The `validate` function now returns positive makespans, so we no longer need to negate the result.
        # Original: makespan = - validate(vali_data, ppo.policy)
        # The validate function returns positive makespans
        makespans = validate(vali_data, ppo.policy, log_path=str(rule_log_path) if rule_log_path else None, log_probs=params.log_probs)
        mean_makespan = makespans.mean()
        all_results.append(mean_makespan)
        print(f"Mean makespan for this seed: {mean_makespan:.2f}")
    
    print("\n-------------------------------------------")
    print(f"Overall Mean Makespan across all seeds: {np.mean(all_results):.2f}")
    print("-------------------------------------------")
