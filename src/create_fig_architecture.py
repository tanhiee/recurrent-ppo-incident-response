import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Set up figure
fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=300)
ax.set_xlim(0, 76)
ax.set_ylim(0, 32)
ax.axis('off')

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial']})

# Box styles
box_env = dict(boxstyle='round,pad=0.5,rounding_size=0.5', facecolor='#F3EFE7', edgecolor='#1F2A44', linewidth=1.5)
box_att = dict(boxstyle='round,pad=0.5,rounding_size=0.5', facecolor='#F8E9E9', edgecolor='#1F2A44', linewidth=1.5)
box_obs = dict(boxstyle='round,pad=0.5,rounding_size=0.5', facecolor='#EAF0F6', edgecolor='#1F2A44', linewidth=1.5)
box_agent = dict(boxstyle='round,pad=0.5,rounding_size=0.5', facecolor='#E7F0E9', edgecolor='#2E6B43', linewidth=1.5)

# Banner at top
ax.text(38, 30.5, r'Investigate at $t \ \rightarrow$ noise-free observation at $t+1 \ \rightarrow$ confirmed Restore',
        ha='center', va='center', fontsize=9.5, fontstyle='italic', color='#1F2A44')

# Left column: Environment components
ax.text(12, 23.5, 'SchoolIRSEnv (POMDP)\n$N \\in \\{6,16,24\\}$ hosts', ha='center', va='center',
        fontsize=8.5, fontweight='bold', color='#1F2A44', bbox=box_env)

ax.text(12, 14.5, r'Noisy SIEM channel' + '\n' + r'$P(\mathrm{alert}\mid\mathrm{clean}) = p_{\mathrm{FP}}$' + '\n' + r'$P(\mathrm{alert}\mid\mathrm{comp}) = 1 - p_{\mathrm{omit}}$',
        ha='center', va='center', fontsize=8, color='#1F2A44', bbox=box_env)

ax.text(12, 5.5, 'Stochastic attacker\nspread 0.35 / reentry 0.10', ha='center', va='center',
        fontsize=8, color='#1F2A44', bbox=box_att)

# Center: Observation (3 channels, NO Bayesian belief filter)
ax.text(36, 23.5, r'Observation $o_t \in \mathbb{R}^{3N}$' + '\n' + r'$[o^{\mathrm{alert}}, u, o^{\mathrm{down}}]$' + '\n' + '($C=3$ base channels)',
        ha='center', va='center', fontsize=8.5, fontweight='bold', color='#1F2A44', bbox=box_obs)

# Right column: Agent & Action
ax.text(61, 23.5, r'Recurrent PPO' + '\n' + r'LSTM hidden $h_t \in [-1,1]^{64}$' + '\n' + '(approx. sufficient stat.)',
        ha='center', va='center', fontsize=8.5, fontweight='bold', color='#2E6B43', bbox=box_agent)

ax.text(61, 9.5, r'Action $a_t$' + '\n' + r'Investigate $\rightarrow$ Restore' + '\n' + r'(action mask $m_t$ when $N \geq 16$)',
        ha='center', va='center', fontsize=8.5, fontweight='bold', color='#2E6B43', bbox=box_agent)

# Arrows
arrow_kw = dict(arrowstyle='->,head_width=0.35,head_length=0.5', lw=1.5, color='#333333')
arrow_blue = dict(arrowstyle='->,head_width=0.35,head_length=0.5', lw=1.5, color='#2B6FA8')

# Env -> Obs
ax.annotate('', xy=(27.5, 23.5), xytext=(22.5, 23.5), arrowprops=arrow_kw)
ax.text(25, 24.8, r'$o_t$', ha='center', va='center', fontsize=8, color='#555555')

# Obs -> RecurrentPPO
ax.annotate('', xy=(49.5, 23.5), xytext=(44.5, 23.5), arrowprops=arrow_kw)
ax.text(47, 24.8, 'obs', ha='center', va='center', fontsize=8, color='#555555')

# RecurrentPPO -> Action
ax.annotate('', xy=(61, 14.5), xytext=(61, 18.5), arrowprops=arrow_kw)
ax.text(63.5, 16.5, 'policy', ha='center', va='center', fontsize=8, color='#555555')

# Action -> Env (feedback loop)
ax.annotate('', xy=(22.5, 7.5), xytext=(49, 7.5), arrowprops=arrow_blue)
ax.text(35.5, 9, r'$a_t$ (act on environment)', ha='center', va='center', fontsize=8, color='#2B6FA8')

plt.tight_layout()
plt.savefig('figures/fig_architecture_jnsm.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('figures/fig_architecture_jnsm.png', format='png', bbox_inches='tight', dpi=300)
print('Successfully generated new fig_architecture!')
