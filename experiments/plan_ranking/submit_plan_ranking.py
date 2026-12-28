"""Generate and submit one CPU job per task for eval_plan_ranking.py, each of which also plots its task.

Scripts are written to slurm_scripts/generated/plan_ranking/. Running a job again only evaluates missing checkpoints.

Example:
    python -m experiments.plan_ranking.submit_plan_ranking --smoke --dry_run  # Two checkpoints of task 4.
    python -m experiments.plan_ranking.submit_plan_ranking --dry_run
    python -m experiments.plan_ranking.submit_plan_ranking --env=antsoccer-arena-navigate --hparams=a30_g0.995 --dry_run
"""

import argparse
import os
import subprocess

from experiments.plan_ranking.common import HPARAMS

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SCRIPT_TEMPLATE = """#!/bin/bash

#SBATCH --job-name={name}
#SBATCH --output={repo_dir}/slurm_logs/%x_%j.out
#SBATCH --error={repo_dir}/slurm_logs/%x_%j.err

#SBATCH --partition={partition}{account}
#SBATCH --time={time}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem-per-cpu=4000M

echo "Job ${{SLURM_JOB_NAME}} (${{SLURM_JOB_ID}}) on $(hostname), started $(date)"
set -e
cd {repo_dir}/
source .venv/bin/activate
unset LD_LIBRARY_PATH
{env_setup}
python -m experiments.plan_ranking.eval_plan_ranking \\
    {eval_flags}
python -m experiments.plan_ranking.plot_plan_ranking --envs={env} --hparams={hparams}
echo "Finished $(date)"
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--env', default='cube-double-play', help='Environment (without the task).')
    parser.add_argument('--hparams', default=HPARAMS, help='Hyperparameters in the run groups.')
    parser.add_argument('--tasks', default='1,2,3,4,5')
    parser.add_argument('--seeds', default='0', help='Training seeds.')
    parser.add_argument(
        '--partition',
        default=None,
        help="'batch' (64 cores per user) or 'batch2' (16 per node). Default: 'batch', or 'debug' with --smoke.",
    )
    parser.add_argument('--cpus', type=int, default=12, help='Cores per job.')
    parser.add_argument('--time', default='04:00:00')
    parser.add_argument('--smoke', action='store_true', help='Only evaluate two checkpoints of task 4.')
    parser.add_argument('--dry_run', action='store_true', help='Only write the scripts.')
    args = parser.parse_args()
    if args.smoke:
        args.tasks, args.cpus, args.time = '4', 2, '01:00:00'
    if args.partition is None:
        args.partition = 'debug' if args.smoke else 'batch'

    script_dir = os.path.join(REPO_DIR, 'slurm_scripts', 'generated', 'plan_ranking')
    os.makedirs(script_dir, exist_ok=True)
    os.makedirs(os.path.join(REPO_DIR, 'slurm_logs'), exist_ok=True)
    # Locomotion environments render a frame when they are created.
    env_setup = 'export MUJOCO_GL=egl\n' if args.env.startswith(('ant', 'humanoid', 'pointmaze')) else ''
    for task in args.tasks.split(','):
        env = f'{args.env}-task{task}'
        name = f'plan_ranking_{"smoke_" if args.smoke else ""}{env}'
        eval_flags = [f'--env={env}', f'--hparams={args.hparams}', f'--seeds={args.seeds}', f'--num_workers={args.cpus}']
        if args.smoke:
            eval_flags.append('--checkpoints=offline:1000000,online_frz-bc:2000000')
        script = SCRIPT_TEMPLATE.format(
            name=name,
            repo_dir=REPO_DIR,
            partition=args.partition,
            account='\n#SBATCH --account=batch2' if args.partition == 'batch2' else '',
            time=args.time,
            cpus=args.cpus,
            eval_flags=' \\\n    '.join(eval_flags),
            env=env,
            hparams=args.hparams,
            env_setup=env_setup,
        )
        path = os.path.join(script_dir, f'{name}.sh')
        with open(path, 'w') as f:
            f.write(script)
        if args.dry_run:
            print(f'[dry run] {path}')
        else:
            result = subprocess.run(['sbatch', '--parsable', path], check=True, capture_output=True, text=True)
            print(f'Submitted job {result.stdout.strip()} ({path})')


if __name__ == '__main__':
    main()
