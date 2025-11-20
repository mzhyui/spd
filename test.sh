#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --partition=h200-reserved
#SBATCH --time=72:00:00
#SBATCH --job-name=spd-0h4m
#SBATCH --array=1-1%1
#SBATCH --distribution=pack
#SBATCH --output=/home/mzhyui/slurm_logs/slurm-%A_%a.out

# Create job-specific working directory
WORK_DIR="/tmp/spd-gf-copy-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

# Clone the repository to the job-specific directory
git clone /home/mzhyui/git/spd $WORK_DIR

# Change to the cloned repository directory
cd $WORK_DIR

# Copy the .env file from the original repository for WandB authentication
cp /home/mzhyui/git/spd/.env .env

# Checkout the snapshot branch to ensure consistent code
git checkout run-20251118-080444

# Ensure that dependencies are using the snapshot branch. SLURM might inherit the
# parent environment, so we need to deactivate and unset the virtual environment.
deactivate 2>/dev/null || true
unset VIRTUAL_ENV
uv sync --no-dev --link-mode copy -q
source .venv/bin/activate

# Execute the appropriate command based on array task ID
case $SLURM_ARRAY_TASK_ID in
1) NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 python spd/experiments/tms/tms_decomposition.py --config_json 'json:{"wandb_project": "spd", "wandb_run_name": null, "wandb_run_name_prefix": "", "seed": 0, "C": 20, "n_mask_samples": 1, "ci_fn_type": "mlp", "ci_fn_hidden_dims": [16], "sampling": "continuous", "sigmoid_type": "leaky_hard", "target_module_patterns": ["linear1", "linear2"], "identity_module_patterns": null, "use_delta_component": true, "loss_metric_configs": [{"coeff": 0.003, "classname": "ImportanceMinimalityLoss", "pnorm": 1.0, "p_anneal_start_frac": 1.0, "p_anneal_final_p": null, "p_anneal_end_frac": 1.0, "eps": 1e-12}, {"coeff": 1.0, "classname": "StochasticReconLoss"}, {"coeff": 1.0, "classname": "StochasticReconLayerwiseLoss"}], "output_loss_type": "mse", "lr": 0.001, "steps": 10000, "batch_size": 4096, "gradient_accumulation_steps": 1, "faithfulness_warmup_steps": 200, "faithfulness_warmup_lr": 0.01, "faithfulness_warmup_weight_decay": 0.1, "lr_schedule": "cosine", "lr_exponential_halflife": null, "lr_warmup_pct": 0.0, "out_dir": null, "train_log_freq": 100, "eval_freq": 1000, "eval_batch_size": 4096, "slow_eval_freq": 5000, "n_eval_steps": 100, "slow_eval_on_first_step": true, "save_freq": null, "eval_metric_configs": [{"classname": "CIHistograms", "n_batches_accum": 5}, {"classname": "ComponentActivationDensity"}, {"classname": "PermutedCIPlots", "identity_patterns": ["linear1", "linear2"], "dense_patterns": null}, {"classname": "IdentityCIError", "identity_ci": [{"layer_pattern": "linear1", "n_features": 5}, {"layer_pattern": "linear2", "n_features": 5}], "dense_ci": null}, {"classname": "CI_L0", "groups": null}, {"classname": "CIMeanPerComponent"}, {"coeff": null, "classname": "StochasticHiddenActsReconLoss"}], "ci_alive_threshold": 0.1, "n_examples_until_dead": 4096000, "pretrained_model_class": "spd.experiments.tms.models.TMSModel", "pretrained_model_path": "wandb:goodfire/spd-pre-Sep-2025/runs/0hsp07o4", "pretrained_model_name": null, "pretrained_model_output_attr": null, "tokenizer_name": null, "task_config": {"task_name": "tms", "feature_probability": 0.05, "data_generation_type": "at_least_zero_active"}}' --sweep_id run_20251118_160444 --evals_id tms_5-2 ;;
esac