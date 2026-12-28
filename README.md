# The Cost of Recurrent PPO in Alert-Driven Incident Response

## Overview

Incident response from noisy SIEM alerts is partially observable, so a policy with memory looks like the natural choice. We test that assumption on a simulated school network with false alarms, missed alerts and unreliable investigations.

Under one shared training configuration and ten seeds, Recurrent PPO ranks below both a memoryless MLP-PPO and a static rule-based playbook. The study measures how large that cost is and when learned policies overtake the rules.

## Architecture

![Incident response as a POMDP](assets/architecture.svg)

The environment, `SchoolIRSEnv` (`src/environment.py`), is self-contained and follows the Gymnasium API.

## Key Results

Six hosts, false-positive rate 0.15, ten seeds with 50 episodes each (`src/results/canonical_n6.json`).

| Agent | Return, pooled median (IQR) | Seed mean ± SD | Wasted restores per episode |
|---|---:|---:|---:|
| Recurrent PPO | 3790 (937) | 3189 ± 1612 | 7.4 |
| MLP-PPO | **4667** (298) | 4340 ± 486 | 0.4 |
| Static playbook | 4599 (277) | **4594 ± 34** | **0.0** |

- **Noise:** when the false-positive rate rises from 0.05 to 0.45, median return falls 75.9% for Recurrent PPO and 2.8% for MLP-PPO.
- **When rules fail:** the playbook depends on reliable investigation. Recurrent PPO overtakes it once investigations miss about 43% of real compromises.

![Effect of false-positive rate](figures/fig_fp_robustness.png)

**Limitations.** The ranking holds for this shared configuration, not for every tuning of Recurrent PPO. The 16- and 24-host environments have a known defect: after the network is first cleaned, the attacker keeps a foothold that no action can remove (`src/check_n16_foothold.py`).

## Quick Start

The pinned requirements suit Python 3.9 to 3.11.

```bash
git clone https://github.com/tanhiee/recurrent-ppo-incident-response.git
cd recurrent-ppo-incident-response
pip install -r requirements.txt
cd src

# Evaluate the released seed-0 checkpoints (seconds on CPU)
python run.py evaluate --agent rppo   --model ../models/rppo_seed0.zip   --episodes 50
python run.py evaluate --agent mlpppo --model ../models/mlpppo_seed0.zip --episodes 50

# Train one seed from scratch
python run.py train --agent rppo --seed 0 --timesteps 500000 --out ../models/my_rppo_seed0.zip
```

Expected mean return for seed 0: 3171.07 for Recurrent PPO and 4438.72 for MLP-PPO.

`models/` holds the 20 six-host checkpoints. The other checkpoints and the raw training logs are in the [Zenodo record](https://doi.org/10.5281/zenodo.25061785). `PROVENANCE.md` maps results to scripts and logs; some paths in it refer to that archive.

## Authors

Van Tanh Nguyen, Trung Thanh Le, Thao Anh Nguyen, The Anh Nguyen, Son Tung Tran.

## Citation

```bibtex
@misc{nguyen2026recurrentppo,
  author    = {Nguyen, Van Tanh and Le, Trung Thanh and Nguyen, Thao Anh and Nguyen, The Anh and Tran, Son Tung},
  title     = {The Cost of Recurrent {PPO} in Alert-Driven Incident Response},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25061785}
}
```

## License

CC BY 4.0, as stated in the Zenodo record.
