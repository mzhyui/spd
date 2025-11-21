#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --partition=debug
#SBATCH --time=72:00:00
#SBATCH --job-name=spd-1h0m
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
git checkout run-20251121-024543

# Ensure that dependencies are using the snapshot branch. SLURM might inherit the
# parent environment, so we need to deactivate and unset the virtual environment.
deactivate 2>/dev/null || true
unset VIRTUAL_ENV
uv sync --no-dev --link-mode copy -q
source .venv/bin/activate

# Execute the appropriate command based on array task ID
case $SLURM_ARRAY_TASK_ID in
1) NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 python spd/experiments/lm/lm_decomposition.py --config_json 'json:{"wandb_project": "spd", "wandb_run_name": null, "wandb_run_name_prefix": "", "seed": 0, "C": 768, "n_mask_samples": 1, "ci_fn_type": "vector_mlp", "ci_fn_hidden_dims": [12], "sampling": "continuous", "sigmoid_type": "leaky_hard", "target_module_patterns": ["transformer.h.1.attn.c_attn"], "identity_module_patterns": null, "use_delta_component": true, "loss_metric_configs": [{"coeff": 0.0003, "classname": "ImportanceMinimalityLoss", "pnorm": 2.0, "p_anneal_start_frac": 0.0, "p_anneal_final_p": 0.3, "p_anneal_end_frac": 1.0, "eps": 1e-12}, {"coeff": 2.0, "classname": "StochasticReconLayerwiseLoss"}], "output_loss_type": "kl", "lr": 0.0003, "steps": 50000, "batch_size": 2, "gradient_accumulation_steps": 1, "faithfulness_warmup_steps": 200, "faithfulness_warmup_lr": 0.01, "faithfulness_warmup_weight_decay": 0.1, "lr_schedule": "cosine", "lr_exponential_halflife": null, "lr_warmup_pct": 0.01, "out_dir": null, "train_log_freq": 100, "eval_freq": 1000, "eval_batch_size": 2, "slow_eval_freq": 5000, "n_eval_steps": 5, "slow_eval_on_first_step": true, "save_freq": null, "eval_metric_configs": [{"classname": "CIHistograms", "n_batches_accum": 5}, {"classname": "ComponentActivationDensity"}, {"classname": "CI_L0", "groups": null}, {"classname": "CEandKLLosses", "rounding_threshold": 0.0}, {"classname": "CIMeanPerComponent"}, {"coeff": null, "classname": "StochasticHiddenActsReconLoss"}], "ci_alive_threshold": 0.0, "n_examples_until_dead": 3276800, "pretrained_model_class": "transformers.GPT2LMHeadModel", "pretrained_model_path": null, "pretrained_model_name": "openai-community/gpt2", "pretrained_model_output_attr": "logits", "tokenizer_name": "openai-community/gpt2", "task_config": {"task_name": "lm", "max_seq_len": 1024, "buffer_size": 1000, "dataset_name": "apollo-research/Skylion007-openwebtext-tokenizer-gpt2", "column_name": "input_ids", "train_data_split": "train", "eval_data_split": "train", "shuffle_each_epoch": true, "is_tokenized": true, "streaming": false}}' --sweep_id run_20251121_104543 --evals_id gpt2 ;;
esac