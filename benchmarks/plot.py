"""Charts for the report/slides from results/results.csv -> results/*.png.  Usage: python benchmarks/plot.py

Side road, last stop: runs after benchmark.py. One block per chart, each reads its experiment's rows from the CSV:
  e1_load.png (E1), e2_scalability.png (E2 vs E3 baseline), e4_handoff.png (E4), e5_failover.png (E5/E6)."""
import csv, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
C = ['#2a78d6', '#eb6834', '#1baf7a']                  # validated categorical slots 1-3 (colour-blind safe)
plt.rcParams.update({'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'axes.edgecolor': '#c3c2b7',
                     'axes.labelcolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'text.color': '#0b0b0b',
                     'axes.grid': True, 'grid.color': '#e8e7e2', 'grid.linewidth': 0.8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 11, 'axes.axisbelow': True})
with open(os.path.join(REPO_ROOT, 'results', 'results.csv')) as f:
    rows = list(csv.DictReader(f))
pick = lambda exp, **kw: [r for r in rows if r['exp'] == exp and all(r.get(k) == str(v) for k, v in kw.items())]

def bars(ax, groups, series, value, labels):
    """Grouped bars: groups on x, one colour per series, value(group, series) -> number or None."""
    w = 0.8 / len(series)
    for j, s in enumerate(series):
        xs = [i + (j - (len(series) - 1) / 2) * w for i in range(len(groups))]
        vs = [value(g, s) for g in groups]
        b = ax.bar(xs, [v or 0 for v in vs], w * 0.92, color=C[j], label=labels[j])
        ax.bar_label(b, [f'{v:.2f}' if v is not None and v < 10 else (f'{v:.0f}' if v else '') for v in vs], fontsize=9, padding=2)
    ax.set_xticks(range(len(groups)))

def save(fig, name, title):
    fig.suptitle(title, x=0.02, ha='left', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=(0, 0.08 if fig.legends else 0, 1, 1)); fig.savefig(os.path.join(REPO_ROOT, 'results', name), dpi=160); plt.close(fig)
    print('wrote results/' + name)

# E1: latency under load (two separate panels, one y-axis each)
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, key, label in zip(axs, ('ttft_med', 'lat_med'), ('Time to first token (s)', 'Total latency (s)')):
    for j, L in enumerate(('128', '512')):
        r = pick('E1_load', prompt_tokens=L)
        ax.plot([int(x['clients']) for x in r], [float(x[key]) for x in r], color=C[j], lw=2, marker='o', ms=7, label=f'{L}-token prompt')
    ax.set_xlabel('Concurrent clients'); ax.set_ylabel(label); ax.set_xticks([1, 4, 8]); ax.set_ylim(bottom=0)
axs[0].legend(frameon=False)
save(fig, 'e1_load.png', 'E1 - Performance under load (median, 2 writers)')

# E2 + E3: scalability vs the single-process baseline
fig, ax = plt.subplots(figsize=(7, 4))
tps = lambda exp, n, **kw: next((float(r['tok_per_s']) for r in pick(exp, clients=n, **kw)), None)
bars(ax, [4, 8], ['base', 1, 2], lambda n, s: tps('E3_baseline', n) if s == 'base' else tps('E2_scalability', n, writers=s),
     ['Single process (baseline)', 'RelayServe, 1 writer', 'RelayServe, 2 writers'])
ax.set_xticklabels(['4 clients', '8 clients']); ax.set_ylabel('Throughput (tokens/s)'); ax.legend(frameon=False, fontsize=9)
save(fig, 'e2_scalability.png', 'E2/E3 - Throughput: adding a writer node (CPU, 3 cores each)')

# E4: cost of the KV-cache handoff
fig, ax = plt.subplots(figsize=(7, 4))
e4 = lambda L, g: next((r for r in pick('E4_handoff', prompt_tokens=L, net_gbps=g)), None)
bars(ax, ['128', '512'], ['0', '1'], lambda L, g: max(0, float(e4(L, g)['handoff_med']) - float(e4(L, g)['gap_med'])) if e4(L, g) else None,
     ['Localhost', 'Simulated 1 Gbit/s link'])
ax.set_xticklabels([f"{L}-token prompt ({e4(L, '0')['kv_mb']} MB KV)" if e4(L, '0') else L for L in ('128', '512')])
ax.set_ylabel('Extra delay of the handoff (s)'); ax.legend(frameon=False)
save(fig, 'e4_handoff.png', 'E4 - Extra delay of the KV-cache handoff')

# E5/E6: recovery time per failure type
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
modes = [('crash', 'replicate'), ('freeze', 'replicate'), ('crash', 'recompute')]
for ax, L in zip(axs, ('128', '512')):
    bars(ax, ['5', '20'], modes, lambda f, m: next((float(r['recovery_med']) for r in pick('E5_failover', prompt_tokens=L, fail=f'{m[0]}@{f}', recovery=m[1])), None),
         ['Crash -> replay backup copy', 'Freeze -> heartbeat timeout -> replay', 'Crash -> recompute (no backup)'])
    ax.set_xticklabels(['fail at token 5', 'fail at token 20']); ax.set_title(f'{L}-token prompt', fontsize=11)
axs[0].set_ylabel('Recovery gap seen by client (s)')
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=9.5)
fig.subplots_adjust(bottom=0.22)
save(fig, 'e5_failover.png', 'E5/E6 - Failover recovery time')
